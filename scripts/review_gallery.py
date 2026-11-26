"""逐张二分类快速审查（本机 HTTP，不上传任何影像）。

用途：把 337 张机器草稿一张张判"可用 / 不可用"，点完自动跳下一张，最后统计可用率。
数据源：`--report-root`（默认 data/_qc/trial_15_v3）下 `<P*>/report.json` 的
`unprompted_candidates`，**按 image 绝对路径去重**（同一张图 2 个候选只审一次，
叠加图画上该图所有候选框与所有轮廓）。排序按 (患者目录名, 图片文件名) 稳定升序。
只读原图与 labelme JSON；判定只写 `--verdicts`（默认 data/_qc/review_verdicts.json）；
绝不写患者目录。缓存 `<--cache-root>/<pid>/<stem>.jpg`（最大边 1400、质量 88）。

用法：
  python scripts/review_gallery.py [--report-root DIR] [--verdicts FILE]
                                   [--cache-root DIR] [--port 8768]
仅监听 127.0.0.1，令牌 + Host 校验。
"""
import argparse
import json
import secrets
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import labelme_io  # noqa: E402

DEFAULT_REPORT_ROOT = ROOT / "data" / "_qc" / "trial_15_v3"
DEFAULT_VERDICTS = ROOT / "data" / "_qc" / "review_verdicts.json"
DEFAULT_CACHE_ROOT = ROOT / "data" / "_qc" / "review_cache"
VERDICTS = ("usable", "unusable")
MAX_SIDE = 1400
JPEG_QUALITY = 88
BOX_COLOR = (30, 110, 240)      # 橙色（BGR）＝机器候选框
POLY_COLOR = (80, 170, 40)      # 绿色（BGR）＝草稿轮廓


# ---------------------------------------------------------------------------
# 数据收集
# ---------------------------------------------------------------------------

def _read_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def load_verdicts(path) -> dict:
    """判定库：{"<image 绝对路径>": {"verdict","at","reviewer"}}；损坏时从空开始。"""
    doc = _read_json(Path(path), {})
    return doc if isinstance(doc, dict) else {}


def _write_json_atomic(path: Path, doc: dict) -> None:
    if not path.parent.exists():
        path.parent.mkdir(parents=True)
    labelme_io.atomic_write_text(
        path, json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False))


def _shapes_of(json_path) -> list[dict]:
    if not json_path:
        return []
    doc = _read_json(Path(json_path), {})
    return [s for s in doc.get("shapes", []) if isinstance(s, dict)]


BRIGHT_HINT_EXCLUDE = 0.25   # 与 twin_matching.NON_US_BRIGHT_FRAC 一致：
                             # 白底 >25% 视为文字报告截图，**不进人工审查**；
                             # 不删原图、不删草稿，仅按已有 hint 可逆跳过（不重新读图算像素）。


def collect_items(report_root, *, count_out: dict | None = None) -> list[dict]:
    """扫描报告里的 unprompted_candidates，按 image 绝对路径去重后稳定排序。

    报告里 non_ultrasound_hint 的 screen.bright_frac > 0.25 的图（文字报告截图）
    按绝对路径跳过审查；只用已有 hint、不重新读图，不删原图/草稿。没有 hint 的
    报告照常全进。被跳过张数写进 count_out["n_excluded_bright"]（若传入）。

    返回内部结构（含 candidates/json_path；shapes 按需再解析，见 /image）；
    对外 API 只暴露 id/image/pid/name/score/verdict。
    """
    root = Path(report_root)
    by_image: dict[str, dict] = {}
    if not root.is_dir():
        if count_out is not None:
            count_out["n_excluded_bright"] = 0
        return []
    excluded_bright: set[str] = set()          # 绝对路径
    excluded_names: set[tuple[str, str]] = set()  # (pid, 文件名) 兜底：真实报告的 hint 只写文件名
    for rp in sorted(root.glob("P*/report.json")):
        rep = _read_json(rp, {})
        pid = rp.parent.name
        for h in rep.get("non_ultrasound_hint", []):
            if not isinstance(h, dict) or not h.get("image"):
                continue
            screen = h.get("screen") or {}
            frac = screen.get("bright_frac") if isinstance(screen, dict) else None
            if not (isinstance(frac, (int, float)) and frac > BRIGHT_HINT_EXCLUDE):
                continue
            raw = str(h["image"])
            p = Path(raw)
            if p.is_absolute():
                excluded_bright.add(str(p.resolve()))
            else:
                # report/hint 里的 image 实际是 basename（例：20210415151144752.jpg）
                excluded_bright.add(str((rp.parent / p).resolve()))
                if rep.get("source_dir"):
                    excluded_bright.add(str((Path(rep["source_dir"]) / p).resolve()))
            excluded_names.add((pid, p.name))
        for c in rep.get("unprompted_candidates", []):
            image = c.get("image")
            if not image:
                continue
            key = str(Path(image).resolve())
            entry = by_image.get(key)
            if entry is None:
                entry = {"id": key, "image": key, "pid": pid,
                         "name": Path(key).name, "score": None,
                         "candidates": [], "json_path": None, "states": []}
                by_image[key] = entry
            entry["candidates"].append({"box": c.get("box"), "score": c.get("score"),
                                        "state": c.get("state")})
            entry["states"].append(c.get("state"))
            s = c.get("score")
            if isinstance(s, (int, float)) and (entry["score"] is None or s > entry["score"]):
                entry["score"] = float(s)
            if c.get("json_path") and entry["json_path"] is None:
                entry["json_path"] = c["json_path"]
    excluded_keys = {k for k, v in by_image.items()
                     if k in excluded_bright or (v["pid"], v["name"]) in excluded_names}
    items = sorted((v for k, v in by_image.items() if k not in excluded_keys),
                   key=lambda e: (e["pid"], e["name"], e["image"]))
    if count_out is not None:
        count_out["n_excluded_bright"] = len(excluded_keys)
    return items


def item_shapes(it: dict) -> list[dict]:
    """按需解析该图对应的 labelme JSON 轮廓（/image 时才读，避免每次请求扫全量）。"""
    return _shapes_of(it.get("json_path"))


def _public_item(it: dict, verdicts: dict) -> dict:
    v = verdicts.get(it["id"])
    return {"id": it["id"], "image": it["image"], "pid": it["pid"], "name": it["name"],
            "score": it["score"], "verdict": v.get("verdict") if isinstance(v, dict) else None}


# ---------------------------------------------------------------------------
# 叠加缓存
# ---------------------------------------------------------------------------

def _json_mtime(it: dict) -> float:
    if not it.get("json_path"):
        return 0.0
    p = Path(it["json_path"])
    return p.stat().st_mtime if p.is_file() else 0.0


def overlay_path(it: dict, cache_root) -> Path:
    return Path(cache_root) / it["pid"] / f"{Path(it['name']).stem}.jpg"


def ensure_overlay(it: dict, cache_root) -> Path:
    """生成（或复用）叠加预览：橙色=全部候选框，绿色=全部 JSON 轮廓。

    缓存存在且不比 JSON 旧就复用；只缩不放（最大边 1400），质量 88。
    """
    out = overlay_path(it, cache_root)
    if out.is_file() and out.stat().st_mtime >= _json_mtime(it):
        return out
    image = cv2.imread(str(it["image"]), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"读不到原图: {it['image']}")
    h, w = image.shape[:2]
    u = max(1.0, max(h, w) / 900.0)
    for c in it.get("candidates", []):
        box = c.get("box")
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), BOX_COLOR, max(2, int(round(3 * u))))
    shapes = it["shapes"] if "shapes" in it else item_shapes(it)
    for s in shapes:
        pts = s.get("points") or []
        if len(pts) < 3:
            continue
        cv2.polylines(image, [np.array(pts, np.int32)], True, POLY_COLOR,
                      max(2, int(round(3 * u))))
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    if not out.parent.exists():
        out.parent.mkdir(parents=True)
    if not cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise IOError(f"缓存写入失败: {out}")
    return out


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------

def wilson_interval(k: int, n: int, z: float = 1.96):
    """Wilson 95% 区间；n=0 返回 (None, None)。"""
    if n <= 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def compute_stats(items: list[dict], verdicts: dict) -> dict:
    """rate 只按已判定算（分母 n_judged）；n=0 时 rate/CI 为 null。"""
    n_total = len(items)
    n_usable = n_unusable = 0
    for it in items:
        v = verdicts.get(it["id"])
        state = v.get("verdict") if isinstance(v, dict) else None
        if state == "usable":
            n_usable += 1
        elif state == "unusable":
            n_unusable += 1
    n_judged = n_usable + n_unusable
    rate = round(n_usable / n_judged, 4) if n_judged else None
    lo, hi = wilson_interval(n_usable, n_judged)
    return {"n_total": n_total, "n_judged": n_judged, "n_usable": n_usable,
            "n_unusable": n_unusable, "n_pending": n_total - n_judged,
            "usable_rate": rate, "ci95_low": lo, "ci95_high": hi}


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------

PAGE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>逐张快速审查 · 本机</title>
<style>
body{margin:0;font:15px/1.5 -apple-system,sans-serif;background:#0f1418;color:#e8eef3}
header{padding:10px 18px;background:#161d23;border-bottom:1px solid #28333c;font-size:13px}
#bar{height:4px;background:#28333c}#fill{height:4px;background:#2e9e5b;width:0}
main{padding:12px 18px;max-width:1500px;margin:0 auto}
#meta{font-size:15px;margin:6px 0 10px}
#wrap{display:flex;justify-content:center;background:#000;border-radius:10px;min-height:320px}
#pic{max-width:100%;max-height:calc(100vh - 300px);object-fit:contain;display:block;cursor:default}
#btns{display:flex;gap:14px;margin-top:14px}
#btns button{font-size:20px;padding:14px 0;border-radius:12px;border:0;cursor:pointer;flex:1;color:#fff}
#ok{background:#1e8e4a}#no{background:#b3261e}
#sub{display:flex;gap:10px;margin-top:10px;flex-wrap:wrap}
#sub button,#sub a{font-size:14px;padding:8px 14px;border-radius:8px;border:1px solid #3a4a56;background:#1b242c;color:#dbe6ee;cursor:pointer;text-decoration:none}
#msg{color:#ffcf70;font-size:13px;min-height:20px;margin-top:8px}
#done{display:none;background:#161d23;border:1px solid #28333c;border-radius:12px;padding:22px;margin-top:14px}
#done h2{margin:.2em 0}
.small{color:#93a5b3;font-size:13px}
kbd{background:#2a353e;border-radius:4px;padding:1px 6px;font-size:12px}
</style></head><body>
<header>逐张二分类审查 · <kbd>A</kbd> 可用 / <kbd>D</kbd> 不可用 / <kbd>←</kbd> 上一张 / <kbd>U</kbd> 撤销 ·
橙色=机器候选框 绿色=草稿轮廓 · 大图点击不判定 · 真实影像只在本机，不上传
<span id="excludednote" class="small"></span></header>
<div id="bar"><div id="fill"></div></div>
<main>
<div id="meta">加载中…</div>
<div id="wrap"><img id="pic" alt=""></div>
<div id="btns">
  <button id="ok">可用 (A)</button>
  <button id="no">不可用 (D)</button>
</div>
<div id="sub">
  <button id="prev">上一张 (←)</button>
  <button id="undo">撤销 (U)</button>
  <button id="csv">导出 CSV</button>
  <span class="small" id="hint"></span>
</div>
<div id="msg"></div>
<div id="done"><h2>全部审完</h2><div id="donebody" class="small"></div></div>
</main>
<script>
const token=new URLSearchParams(location.search).get("token");
const $=id=>document.getElementById(id);
let items=[],idx=0,verdicts={},history=[],pre=new Image(),t0=Date.now();
async function api(path,body){
  const r=await fetch(path+(path.includes("?")?"&":"?")+"token="+encodeURIComponent(token),
    {method:body?"POST":"GET",headers:body?{"Content-Type":"application/json","X-Review-Token":token}:{},
     body:body?JSON.stringify(body):undefined});
  const d=await r.json(); if(!r.ok) throw Error(d.error||"失败"); return d;
}
const short=n=>n||"";
function pending(){return items.filter(it=>!verdicts[it.id]);}
function firstPending(from=0){for(let i=from;i<items.length;i++)if(!verdicts[items[i].id])return i;return -1;}
function cur(){return items[idx]||null;}
function fill(){
  const judged=items.filter(it=>verdicts[it.id]).length;
  $("fill").style.width=(items.length?100*judged/items.length:0)+"%"; 
  $("meta").textContent=`第 ${Math.min(idx+1,items.length)}/${items.length} 张 · 已判 ${judged} · 待判 ${items.length-judged}`;
}
function show(i){
  idx=i; const it=cur();
  if(!it){ $("pic").removeAttribute("src"); $("hint").textContent=""; $("done").style.display="block"; return; }
  $("done").style.display="none";
  $("pic").src="/image?token="+encodeURIComponent(token)+"&id="+idx;
  $("hint").textContent=it.pid+" · "+short(it.name)+(it.score!=null?" · score="+it.score:"")+
    (verdicts[it.id]?` · 当前判定：${verdicts[it.id]}`:"");
  fill();
  const nxt=firstPending(i+1); if(nxt>=0){ pre=new Image(); pre.src="/image?token="+encodeURIComponent(token)+"&id="+nxt; }
}
async function judge(v){
  const it=cur(); if(!it||!["usable","unusable"].includes(v))return;
  const prev=verdicts[it.id]||null;
  verdicts[it.id]=v; history.push({id:it.id,prev});           // 乐观更新：连按不卡
  const at=idx; showNextFrom(at);
  try{
    await api("/api/verdict",{id:it.id,verdict:v});
    $("msg").textContent="";
  }catch(e){
    if(prev)verdicts[it.id]=prev; else delete verdicts[it.id];
    $("msg").textContent="写入失败："+e.message+"（已回滚该张）";
    show(at);
  }
}
function showNextFrom(i){
  const nxt=firstPending(i+1);
  if(nxt>=0){ show(nxt); return; }
  const any=firstPending(0);
  if(any>=0){ show(any); return; }
  idx=items.length; show(idx); finish();
}
async function undo(){
  const last=history.pop();
  if(!last){ $("msg").textContent="没有可撤销的判定。"; return; }
  if(last.prev)verdicts[last.id]=last.prev; else delete verdicts[last.id];
  try{ await api("/api/undo",{id:last.id}); }catch(e){ $("msg").textContent=e.message; }
  const i=items.findIndex(it=>it.id===last.id);
  if(i>=0)show(i);
}
async function finish(){
  fill();
  try{
    const s=await api("/api/stats");
    const secs=Math.round((Date.now()-t0)/1000);
    const rate=s.usable_rate==null?"—":(100*s.usable_rate).toFixed(1)+"%";
    const ci=s.ci95_low==null?"—":`${(100*s.ci95_low).toFixed(1)}%–${(100*s.ci95_high).toFixed(1)}%`;
    $("donebody").innerHTML=`总数 ${s.n_total} · 可用 ${s.n_usable} · 不可用 ${s.n_unusable} · `+
      `可用率 ${rate}（95% CI ${ci}）· 耗时 ${Math.floor(secs/60)}分${secs%60}秒`+
      `<br>已排除 ${s.n_excluded_bright} 张白底图（文字报告截图，未删原图/草稿）`+
      `<br>判定库：${VERDICTS_PATH}`;
  }catch(e){ $("donebody").textContent=e.message; }
}
function csv(){
  api("/api/items").then(d=>{
    const rows=[["pid","name","score","verdict","image"]].concat(
      d.items.map(it=>[it.pid,it.name,it.score??"",it.verdict??"",it.image]));
    const text=rows.map(r=>r.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(",")).join("\n");
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob(["\ufeff"+text],{type:"text/csv;charset=utf-8"}));
    a.download="review_verdicts.csv";a.click();URL.revokeObjectURL(a.href);
  }).catch(e=>$("msg").textContent=e.message);
}
async function boot(){
  const d=await api("/api/items");
  items=d.items; verdicts={};
  items.forEach(it=>{if(it.verdict)verdicts[it.id]=it.verdict});
  if(!items.length){$("meta").textContent="没有候选。";return;}
  const i=firstPending(0);
  if(i<0){idx=items.length;fill();$("done").style.display="block";finish();}
  else show(i);
  api("/api/stats").then(s=>{$("excludednote").textContent=
    "已排除 "+s.n_excluded_bright+" 张白底图（文字报告截图，未删原图/草稿）";}).catch(()=>{});
}
$("ok").onclick=()=>judge("usable");
$("no").onclick=()=>judge("unusable");
$("prev").onclick=()=>{ if(idx>0){ idx=Math.max(0,idx-1); while(idx>0&&!cur())idx--; show(idx);} };
$("undo").onclick=undo;
$("csv").onclick=csv;
document.addEventListener("keydown",e=>{
  if(e.target&&/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return;
  const k=e.key;
  if(k==="a"||k==="A"||k==="1"){e.preventDefault();judge("usable");}
  else if(k==="d"||k==="D"||k==="2"){e.preventDefault();judge("unusable");}
  else if(k==="ArrowLeft"){e.preventDefault();$("prev").onclick();}
  else if(k==="u"||k==="U"){e.preventDefault();undo();}
});
$("msg").textContent="";
boot().catch(e=>{$("msg").textContent="加载失败："+e.message});
</script></body></html>'''


# ---------------------------------------------------------------------------
# HTTP 服务
# ---------------------------------------------------------------------------

def make_server(report_root, verdicts_path, cache_root, port: int = 8768):
    token = secrets.token_urlsafe(24)
    verdicts_path = Path(verdicts_path).resolve()
    cache_root = Path(cache_root).resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send_body(self, status, content, content_type):
            data = content if isinstance(content, bytes) else content.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def json(self, status, payload):
            self.send_body(status, json.dumps(payload, ensure_ascii=False),
                           "application/json; charset=utf-8")

        def gate(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.json(403, {"error": "仅本机"})
                return None
            if not secrets.compare_digest(q.get("token", [""])[0], token):
                self.json(403, {"error": "令牌不对"})
                return None
            return u, q

        def do_GET(self):
            auth = self.gate()
            if auth is None:
                return
            u, q = auth
            try:
                if u.path == "/":
                    page = PAGE.replace("VERDICTS_PATH", json.dumps(str(verdicts_path)))
                    self.send_body(200, page, "text/html; charset=utf-8")
                elif u.path == "/api/items":
                    items = collect_items(report_root)
                    verdicts = load_verdicts(verdicts_path)
                    self.json(200, {"items": [_public_item(it, verdicts) for it in items]})
                elif u.path == "/api/stats":
                    count = {}
                    items = collect_items(report_root, count_out=count)
                    s = compute_stats(items, load_verdicts(verdicts_path))
                    s["n_excluded_bright"] = count["n_excluded_bright"]
                    self.json(200, s)
                elif u.path == "/image":
                    try:
                        i = int(q.get("id", ["-1"])[0])
                    except ValueError:
                        raise ValueError("id 必须是整数索引")
                    items = collect_items(report_root)
                    if not 0 <= i < len(items):
                        raise ValueError("图片索引越界（只允许 /api/items 里的图）")
                    it = items[i]
                    it["shapes"] = item_shapes(it)
                    path = ensure_overlay(it, cache_root)
                    self.send_body(200, Path(path).read_bytes(), "image/jpeg")
                else:
                    self.json(404, {"error": "没有这个页面"})
            except (KeyError, ValueError, OSError) as exc:
                self.json(400, {"error": str(exc)})

        def do_POST(self):
            auth = self.gate()
            if auth is None:
                return
            u, _ = auth
            if not secrets.compare_digest(self.headers.get("X-Review-Token", ""), token):
                self.json(403, {"error": "禁止写入"})
                return
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                items = collect_items(report_root)
                ids = {it["id"] for it in items}
                verdicts = load_verdicts(verdicts_path)
                if u.path == "/api/verdict":
                    cid = payload.get("id")
                    v = payload.get("verdict")
                    if v not in VERDICTS:
                        raise ValueError("verdict 只允许 usable/unusable")
                    if cid not in ids:
                        raise ValueError("id 不在本批候选中（只接受 /api/items 里的 id）")
                    verdicts[cid] = {"verdict": v,
                                     "at": datetime.now().isoformat(timespec="seconds"),
                                     "reviewer": payload.get("reviewer") or "本机"}
                    _write_json_atomic(verdicts_path, verdicts)
                    s = compute_stats(items, verdicts)
                    self.json(200, {"n_usable": s["n_usable"], "n_unusable": s["n_unusable"],
                                    "n_total": s["n_total"], "rate": s["usable_rate"]})
                elif u.path == "/api/undo":
                    cid = payload.get("id")
                    if cid not in ids:
                        raise ValueError("id 不在本批候选中")
                    verdicts.pop(cid, None)
                    _write_json_atomic(verdicts_path, verdicts)
                    s = compute_stats(items, verdicts)
                    self.json(200, {"n_usable": s["n_usable"], "n_unusable": s["n_unusable"],
                                    "n_total": s["n_total"], "rate": s["usable_rate"]})
                else:
                    self.json(404, {"error": "没有这个接口"})
            except (KeyError, ValueError, OSError, json.JSONDecodeError) as exc:
                self.json(400, {"error": str(exc)})

    server = HTTPServer(("127.0.0.1", port), Handler)
    return server, f"http://127.0.0.1:{server.server_port}/?token={token}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--verdicts", type=Path, default=DEFAULT_VERDICTS)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    count = {}
    items = collect_items(args.report_root, count_out=count)
    print(f"共 {len(items)} 张待审（按图去重）；已排除白底图 {count['n_excluded_bright']} 张"
          "（文字报告截图，未删原图/草稿）；判定库：" + str(args.verdicts), flush=True)
    server, url = make_server(args.report_root, args.verdicts, args.cache_root, args.port)
    print(url, flush=True)
    print("A 可用 / D 不可用 / ← 上一张 / U 撤销；Ctrl+C 结束。真实影像只在本机，不上传。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
