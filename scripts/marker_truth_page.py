"""本机原图标点页。不画检测结果，不写入患者目录。

用法：python scripts/marker_truth_page.py --port 8766
标点保存到 data/_qc/manual_truth/markers.json。
"""
import argparse
import json
import secrets
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import manual_truth, patients, reference  # noqa: E402

PAGE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>原图标记 · 本地真值</title>
<style>
body{margin:0;font:14px/1.5 -apple-system,sans-serif;background:#f4f6f8;color:#1b2830}
header{padding:14px 20px;background:#fff;border-bottom:1px solid #d5dee6}
main{display:grid;grid-template-columns:280px 1fr 280px;gap:12px;padding:12px}
section{background:#fff;border:1px solid #d5dee6;border-radius:10px;padding:12px;min-width:0}
button{font:inherit;padding:7px 10px;border:1px solid #b7c6d2;border-radius:6px;background:#fff;cursor:pointer}
button.primary{background:#175faa;color:#fff;border-color:#175faa}
.item{display:block;width:100%;text-align:left;margin:4px 0;font-size:12px}
.item.on{border-color:#175faa;background:#eaf4ff}
canvas{max-width:100%;border:1px solid #d5dee6;cursor:crosshair;touch-action:none}
.msg{white-space:pre-wrap;background:#f3f7fa;padding:8px;border-radius:6px}
.warn{color:#8a4b12}
</style></head><body>
<header><b>原图标记</b> · 下面只剩超声图。商标和签名已去掉。点测量标记的中心；这张图确实没有标记时，按「没有测量标记」。留空不算没有。不上传，不写入患者目录。</header>
<main>
<section><div id="list"></div></section>
<section><canvas id="c" width="640" height="480"></canvas><p class="msg" id="msg">选择一张图。</p></section>
<section>
<p>已标 <b id="n">0</b> 个点。点一下图像中心附近。</p>
<p><button id="undo">撤销最后一点</button> <button id="clear">清空点</button></p>
<label>分组（不确定就留空；每组 4 个编号，从 1 开始，分号分隔）<br>
<textarea id="groups" rows="3" style="width:100%"></textarea></label>
<p><button class="primary" id="save">保存这些点</button></p>
<p><button id="none">这张图没有测量标记</button></p>
<p class="warn">不要对照之前的红圈回忆位置。分组拿不准可以先只存点。</p>
</section>
</main>
<script>
const token=new URLSearchParams(location.search).get("token");
const $=id=>document.getElementById(id);
let items=[],cur=null,img=new Image(),points=[];
async function api(path,body){
  const r=await fetch(path+(path.includes("?")?"&":"?")+"token="+encodeURIComponent(token),{method:body?"POST":"GET",headers:body?{"Content-Type":"application/json","X-Review-Token":token}:{},body:body?JSON.stringify(body):undefined});
  const d=await r.json(); if(!r.ok) throw Error(d.error||"失败"); return d;
}
function draw(){const c=$("c"),x=c.getContext("2d");x.clearRect(0,0,c.width,c.height);if(!cur)return;x.drawImage(img,0,0);
  const u=Math.max(1,c.width/700);points.forEach((p,i)=>{x.strokeStyle="#c0392b";x.lineWidth=2*u;x.beginPath();x.arc(p[0],p[1],10*u,0,6.3);x.stroke();x.fillStyle="#c0392b";x.font=(16*u)+"px sans-serif";x.fillText(String(i+1),p[0]+12*u,p[1]-8*u);});
  $("n").textContent=points.length;}
function show(e){cur=e;points=(e.saved&&e.saved.points)?e.saved.points.map(p=>[p[0],p[1]]):[];
  $("groups").value=(e.saved&&e.saved.groups)?e.saved.groups.map(g=>g.map(i=>i+1).join(",")).join(";"):"";
  img.onload=()=>{$("c").width=img.naturalWidth;$("c").height=img.naturalHeight;draw();};
  img.src="/image?token="+encodeURIComponent(token)+"&key="+encodeURIComponent(e.key);
  $("msg").textContent=(e.saved?("已保存"+(e.saved.no_markers?"：无标记":" "+e.saved.points.length+" 点")):"未保存")+" · "+e.width+"×"+e.height+"\n"+e.key;
  document.querySelectorAll(".item").forEach(b=>b.classList.toggle("on",b.dataset.key===e.key));}
async function reload(keep){items=(await api("/api/list")).images;const box=$("list");box.replaceChildren();
  items.forEach(e=>{const b=document.createElement("button");b.className="item";b.dataset.key=e.key;
    b.textContent=(e.saved?(e.saved.no_markers?"无标记":e.saved.points.length+"点"):"未标")+" · "+e.key;b.onclick=()=>show(e);box.appendChild(b);});
  const next=items.find(e=>e.key===keep)||items.find(e=>!e.saved)||items[0];if(next)show(next);}
$("c").onclick=e=>{if(!cur)return;const r=$("c").getBoundingClientRect();
  points.push([Math.round((e.clientX-r.left)*$("c").width/r.width),Math.round((e.clientY-r.top)*$("c").height/r.height)]);draw();};
$("undo").onclick=()=>{points.pop();draw();};$("clear").onclick=()=>{points=[];$("groups").value="";draw();};
function groups(){return $("groups").value.split(/[;；\n]+/).filter(s=>s.trim()).map(s=>s.split(/[,，\s]+/).filter(Boolean).map(v=>Number(v)-1));}
async function send(body){try{const r=await api("/api/save",body);await reload(cur.key);$("msg").textContent="已保存到人工标记文件。"+r.n_points+" 点。";}catch(e){$("msg").textContent=e.message;}}
$("save").onclick=()=>send({key:cur.key,no_markers:false,points,groups:groups(),sha256:cur.sha256});
$("none").onclick=()=>{if(points.length){$("msg").textContent="先清空点，再标明无标记。";return;}send({key:cur.key,no_markers:true,points:[],groups:[],sha256:cur.sha256});};
reload();
</script></body></html>'''


def _kind(width: int, height: int) -> str:
    """只把约 4:3 的大图留给人标。小图是商标，640 方图在五份报告里字节相同，是模板图。"""
    if min(width, height) < 200:
        return "logo"
    if abs(width - height) <= 2:
        return "template_square"
    if min(width, height) >= 400 and 1.15 <= width / height <= 1.6:
        return "ultrasound"
    return "other"


def candidate_rows(root: Path, run_dir: Path) -> tuple[list[dict], list[dict]]:
    rows, skipped, seen = [], [], set()
    saved = manual_truth.load_truth(manual_truth.truth_path(root / "data" / "_qc"))["images"]
    for patient in sorted(p for p in run_dir.iterdir() if (p / "results.json").is_file()):
        doc = json.loads((patient / "results.json").read_text(encoding="utf-8"))
        d = patients.safe_pid_dir(root / "data" / "patients", doc["pid"])
        for item in doc["results"]:
            image = reference.resolve_image(d, item["image"])
            digest = reference._digest(image)
            key = f"{doc['pid']}/{item['image']}"
            kind = _kind(item["width"], item["height"])
            entry = {"key": key, "pid": doc["pid"], "image": item["image"],
                     "width": item["width"], "height": item["height"],
                     "sha256": digest, "kind": kind}
            if kind != "ultrasound" or digest in seen:
                entry["reason"] = "duplicate" if digest in seen else kind
                skipped.append(entry)
                seen.add(digest)
                continue
            seen.add(digest)
            rows.append({**entry, "saved": saved.get(key)})
    return rows, skipped


def make_server(root: Path, run_dir: Path, port: int):
    token = secrets.token_urlsafe(24)
    listed, _skipped = candidate_rows(root, run_dir)
    rows = {row["key"]: row for row in listed}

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
            self.send_body(status, json.dumps(payload, ensure_ascii=False), "application/json; charset=utf-8")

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
                    self.send_body(200, PAGE, "text/html; charset=utf-8")
                elif u.path == "/api/list":
                    fresh, skipped = candidate_rows(root, run_dir)
                    rows.clear()
                    rows.update({row["key"]: row for row in fresh})
                    self.json(200, {"images": fresh, "n_skipped": len(skipped)})
                elif u.path == "/image":
                    row = rows[q.get("key", [""])[0]]
                    d = patients.safe_pid_dir(root / "data" / "patients", row["pid"])
                    image = reference.resolve_image(d, row["image"])
                    ok, buf = cv2.imencode(".png", cv2.imread(str(image)))
                    if not ok:
                        raise ValueError("图像解码失败")
                    self.send_body(200, buf.tobytes(), "image/png")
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
                row = rows[payload["key"]]
                if payload.get("sha256") != row["sha256"]:
                    raise ValueError("图像内容已变，请刷新后再标")
                d = patients.safe_pid_dir(root / "data" / "patients", row["pid"])
                image = reference.resolve_image(d, row["image"])
                saved = manual_truth.save_mark(root / "data" / "_qc", row["key"], image, payload,
                                               row["width"], row["height"])
                self.json(200, saved)
            except (KeyError, ValueError, OSError) as exc:
                self.json(400, {"error": str(exc)})

    server = HTTPServer(("127.0.0.1", port), Handler)
    return server, f"http://127.0.0.1:{server.server_port}/?token={token}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    latest = (ROOT / "data" / "_qc" / "caliper_auto_v1" / "LATEST.txt").read_text(encoding="utf-8").strip()
    run = args.run or (ROOT / latest)
    server, url = make_server(ROOT, run, args.port)
    print(url, flush=True)
    print(f"原图来自 {run}。保存到 data/_qc/manual_truth/markers.json。Ctrl+C 结束。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
