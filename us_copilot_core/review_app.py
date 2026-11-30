"""轻量终审工作台：不依赖 torch、PDF 解析、MCP 或模型权重。

只提供跨平台工作区、任务导入、打开成型标注终审和导出。
本机 HTTP 服务；任务清单与 UI 不返回患者绝对路径、身份标识或 token。
"""
from __future__ import annotations

import argparse
import html
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from .labelme_io import atomic_write_text

SCHEMA_VERSION = 1
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def default_workspace() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "US-Copilot" / "workspace"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "US-Copilot" / "workspace"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "us-copilot" / "workspace"


def workspace_path(raw=None) -> Path:
    # US_COPILOT_WORKSPACE 方便打包和测试；普通用户通过 UI 选目录。
    return Path(raw or os.environ.get("US_COPILOT_WORKSPACE") or default_workspace()).expanduser().resolve()


def write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False))


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def validate_workspace(path: Path) -> None:
    """禁止把应用目录、home、盘符根目录当工作区；不扫描患者目录。"""
    path = Path(path).expanduser().resolve()
    app_root = Path(__file__).resolve().parents[1]
    forbidden = [Path.home().resolve(), app_root, *path.parents]
    if path in forbidden:
        raise ValueError("请为工作区选择一个单独的子文件夹，不要选用户主目录、磁盘根目录或程序目录。")
    if path.exists() and not path.is_dir():
        raise ValueError("工作区路径不是文件夹。")


def init_workspace(path: Path) -> Path:
    validate_workspace(path)
    path.mkdir(parents=True, exist_ok=True)
    config = path / "workspace.json"
    if not config.exists():
        write_json(config, {"schema_version": SCHEMA_VERSION, "created_at": now(),
                            "jobs": [], "current_job": None})
    return path


def public_job(job: dict, path: Path) -> dict:
    counts = job.get("counts") or {}
    return {"id": job["id"], "name": job["name"], "created_at": job["created_at"],
            "updated_at": job.get("updated_at"), "n_items": counts.get("n_items", 0),
            "n_judged": counts.get("n_judged", 0),
            "has_images": counts.get("n_items", 0) > 0}


def list_jobs(path: Path) -> list[dict]:
    config = read_json(path / "workspace.json", {})
    jobs = [read_json(path / "jobs" / f"{jid}" / "job.json", None)
            for jid in config.get("jobs", []) if isinstance(jid, str)]
    return sorted((j for j in jobs if j), key=lambda j: j.get("updated_at") or "", reverse=True)


def job_dir(path: Path, job_id: str) -> Path:
    if not isinstance(job_id, str) or len(job_id) > 80 or not all(c.isalnum() or c in "-_" for c in job_id):
        raise ValueError("任务 ID 无效。")
    job = path / "jobs" / job_id
    if not (job / "job.json").is_file():
        raise ValueError("任务不存在。")
    return job


def refresh_job(job: dict, path: Path) -> dict:
    import review_gallery as gallery
    root = job_dir(path, job["id"]) / "report"
    count = {}
    items = gallery.collect_items(root, count_out=count)
    stats = gallery.compute_stats(items, gallery.load_verdicts(job_dir(path, job["id"]) / "verdicts.json"))
    job["counts"] = {"n_items": len(items), "n_judged": stats["n_judged"], "stats": stats}
    return job


def safe_name(raw: str) -> str:
    text = Path(str(raw or "")).name.strip()
    if text in ("", ".", ".."):
        raise ValueError("患者目录名无效。")
    return "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in text)


def _candidate_image(c: dict, source: Path) -> Path | None:
    raw = c.get("image")
    if not isinstance(raw, str) or not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else source / p


def import_labelme(source: Path, name=None) -> dict:
    """导入图片+同名 Labelme JSON；只建引用，不复制、不修改原图。"""
    source = source.expanduser().resolve()
    if not source.is_dir():
        raise ValueError("请选择包含图片的文件夹。")
    records = []
    for path in sorted(source.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        jp = path.with_suffix(".json")
        if not jp.is_file():
            continue
        doc = read_json(jp, {})
        if not isinstance(doc, dict) or not isinstance(doc.get("shapes"), list):
            raise ValueError(f"{path.name} 的同名 JSON 不是有效的 Labelme 标注。")
        shapes = [s for s in doc["shapes"] if isinstance(s, dict) and len(s.get("points") or []) >= 3]
        box = None
        if shapes:
            xs = [float(pt[0]) for s in shapes for pt in s["points"]]
            ys = [float(pt[1]) for s in shapes for pt in s["points"]]
            box = [min(xs), min(ys), max(xs), max(ys)]
        records.append({"id": uuid.uuid4().hex, "image": str(path), "box": box,
                        "score": None, "state": "imported", "json_path": str(jp)})
    if not records:
        raise ValueError("没找到“图片 + 同名 Labelme JSON”。支持 JPG/PNG 等图片；原图不会被修改。")
    # 终审当前收集 P*/report.json；导入目录名保留在任务元信息中。
    return {"folder_id": "P0001", "source_name": safe_name(name or source.name),
            "source_dir": str(source), "unprompted_candidates": records}


def import_reports(source: Path) -> tuple[str, list[dict]]:
    """复用项目已有 P*/report.json；不重定位另一台机器上的旧绝对路径。"""
    root = source.expanduser().resolve()
    reports = sorted(root.glob("P*/report.json")) if root.is_dir() else []
    if not reports:
        raise ValueError("请选择包含 P*/report.json 的报告目录，或选择图片与同名 JSON 所在文件夹。")
    imported = []
    for rp in reports:
        doc = read_json(rp, None)
        if not isinstance(doc, dict):
            raise ValueError(f"读取失败：{rp.parent.name}/report.json")
        doc["folder_id"] = safe_name(rp.parent.name)
        imported.append(doc)
    return "report", imported


def create_job(path: Path, source: Path, name=None) -> dict:
    init_workspace(path)
    if not source:
        raise ValueError("没有选择文件夹。")
    source = Path(source).expanduser().resolve()
    job_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    job = job_dir_for_new(path, job_id)
    try:
        if (source / "report.json").is_file() and source.name.startswith("P"):
            root = source.parent
            kind, docs = import_reports(root)
            docs = [d for d in docs if d.get("folder_id") == source.name]
        else:
            try:
                kind, docs = import_reports(source)
            except ValueError:
                kind, docs = "labelme", [import_labelme(source, name)]
        target = job / "report"
        for doc in docs:
            write_json(target / safe_name(doc["folder_id"]) / "report.json", doc)
        meta = {"id": job_id, "schema_version": SCHEMA_VERSION, "name": str(name or source.name)[:100],
                "kind": kind, "created_at": now(), "updated_at": now()}
        write_json(job / "job.json", meta)
        refresh_job(meta, path)
        write_json(job / "job.json", meta)
        config = read_json(path / "workspace.json", {})
        config.setdefault("jobs", []).append(job_id)
        config["current_job"] = job_id
        write_json(path / "workspace.json", config)
        return meta
    except Exception:
        # 只清理由本次新建、尚未登记到 workspace.json 的空任务；不触碰源目录。
        import shutil
        if job.exists():
            shutil.rmtree(job)
        raise


def job_dir_for_new(path: Path, job_id: str) -> Path:
    return path / "jobs" / job_id


def review_page(job_id: str, token: str) -> str:
    """同一端口内嵌终审；工作区路径不出现在浏览器 URL。"""
    return "/review/" + quote(job_id) + "?token=" + quote(token)


def choose_folder(initial=None) -> str | None:
    """Windows 用系统文件夹对话框，其他平台用 Tk；都不需要命令行的路径输入。"""
    if sys.platform == "win32":
        # PowerShell 的 FolderBrowserDialog 是 Windows 自带组件；输出设为 UTF-8，兼容中文路径。
        script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n"
            "Add-Type -AssemblyName System.Windows.Forms\n"
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog\n"
            "$d.Description = 'Select a folder (read-only import)'\n"
            "$d.ShowNewFolderButton = $false\n"
            "if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) "
            "{ [Console]::Out.Write($d.SelectedPath) }\n"
        )
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-STA", "-Command", script],
                stderr=subprocess.DEVNULL, timeout=300)
            picked = out.decode("utf-8", errors="replace").strip()
            return picked or None
        except (OSError, subprocess.SubprocessError):
            return None
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except tk.TclError:
        pass
    try:
        picked = filedialog.askdirectory(parent=root, initialdir=initial or str(Path.home()),
                                         title="选择文件夹（只读导入，不修改原图）")
    finally:
        root.destroy()
    return picked or None


class App:
    def __init__(self, workspace: Path):
        self.workspace = init_workspace(workspace)
        self.token = secrets.token_urlsafe(24)
        self.servers = {}
        self.lock = threading.Lock()
        self.exiting = False

    def review_server(self, job_id: str):
        import review_gallery as gallery
        with self.lock:
            if self.exiting:
                raise RuntimeError("应用正在退出。")
            server = self.servers.get(job_id)
            if server is not None:
                return server
            root = job_dir(self.workspace, job_id)
            server, _ = gallery.make_server(root / "report", root / "verdicts.json",
                                            root / "cache", 0, sandbox_root=root / "annotations")
            threading.Thread(target=server.serve_forever, daemon=True,
                             name="review-" + job_id).start()
            self.servers[job_id] = server
            return server

    def export(self, job_id: str, out: Path) -> dict:
        import review_gallery as gallery
        root = job_dir(self.workspace, job_id)
        out = out.expanduser().resolve()
        app_root = Path(__file__).resolve().parents[1].resolve()
        if out == app_root or out in app_root.parents:
            raise ValueError("请选择单独的导出文件夹，不要选程序目录或磁盘根目录。")
        if out == root or root in out.parents:
            raise ValueError("导出目录不能放在任务内部。")
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("导出目录必须为空，避免覆盖旧结果。")
        return gallery.export_reviewed(root / "report", root / "verdicts.json", root / "annotations", out)

    def close(self):
        with self.lock:
            self.exiting = True
            servers = list(self.servers.values())
            self.servers.clear()
        for server in servers:
            server.shutdown()
            server.server_close()


PAGE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>US-Copilot · 成型标注终审</title>
<style>
:root{color-scheme:light;--bg:#f4f5f7;--panel:#fff;--ink:#20242a;--muted:#6b7280;--line:#d9dee5;--blue:#245ea8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1060px;margin:40px auto;padding:0 22px}h1{font-size:26px;margin:0 0 8px}h2{font-size:18px}.sub,.hint{color:var(--muted)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:22px;margin-top:18px}
button{font:inherit;border:1px solid var(--line);border-radius:7px;background:#fff;padding:9px 15px;cursor:pointer;color:var(--ink)}
button.primary{background:var(--blue);border-color:var(--blue);color:white}button:disabled{opacity:.5;cursor:wait}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.grow{flex:1}table{width:100%;border-collapse:collapse;margin-top:12px}
th,td{text-align:left;padding:12px 8px;border-bottom:1px solid var(--line)}th{font-size:13px;color:var(--muted)}
.empty{padding:25px 0;color:var(--muted)}#msg{margin-top:14px;color:#a13434;white-space:pre-wrap}.small{font-size:13px}
a{color:var(--blue);text-decoration:none}#progress{font-size:13px;color:var(--muted)}
</style></head><body><main>
<h1>US-Copilot</h1><div class="sub">成型标注终审 · 本机运行 · 不上传影像</div>
<section class="panel"><h2>开始</h2>
<div class="row"><button class="primary" id="auto">自动出草稿</button><button id="import">导入图片与标注</button><button id="ws">更换工作区</button><button id="check">模型自检</button><span id="progress"></span></div>
<p class="hint">自动出草稿：选择原始患者文件夹（图片，可含 PDF），自动定位并分割，结果直接进入终审。原图只读，机器 JSON 与中间掩膜写工作区。<br>导入已有标注：选择“图片 + 同名 Labelme JSON”所在文件夹，或已有报告目录。人工修改保存在工作区，不改原始标注。<br><span id="modelinfo">读取模型状态…</span></p></section>
<section class="panel"><div class="row"><h2 class="grow">任务</h2><span class="small hint">关闭浏览器不会丢失已保存的修改</span></div>
<div id="jobs" class="empty">正在读取…</div></section>
<div id="msg"></div><p class="small hint">首次导入后点“开始审查”。A/Enter 可用或保存，N 无病灶，R 重标；点轮廓内部选中后可拖动控制点。</p>
</main><script>
const token=new URLSearchParams(location.search).get("token");
async function api(path,body){const r=await fetch(path+(path.includes("?")?"&":"?")+"token="+encodeURIComponent(token),{method:body?"POST":"GET",headers:body?{"Content-Type":"application/json","X-Review-Token":token}:{},body:body?JSON.stringify(body):undefined});const d=await r.json();if(!r.ok)throw Error(d.error||"操作失败");return d;}
function msg(t){document.getElementById("msg").textContent=t||"";}
async function refresh(){try{const d=await api("/api/jobs");const box=document.getElementById("jobs");box.replaceChildren();if(!d.jobs.length){box.textContent="还没有任务。先导入图片与同名 Labelme JSON。";box.className="empty";return;}box.className="";const table=document.createElement("table");table.innerHTML="<thead><tr><th>任务</th><th>图片</th><th>已判定</th><th>操作</th></tr></thead>";const tb=document.createElement("tbody");d.jobs.forEach(j=>{const tr=document.createElement("tr");[j.name,String(j.n_items),String(j.n_judged)].forEach(v=>{const td=document.createElement("td");td.textContent=v;tr.appendChild(td);});const td=document.createElement("td"),a=document.createElement("a"),ex=document.createElement("button");a.href="/review/"+encodeURIComponent(j.id)+"?token="+encodeURIComponent(token);a.textContent=j.has_images?"开始 / 继续审查":"待检查";ex.textContent="导出可用标注";ex.onclick=()=>exportJob(j.id);td.append(a,document.createTextNode(" · "),ex);tr.appendChild(td);tb.appendChild(tr);});table.appendChild(tb);box.appendChild(table);}catch(e){msg(e.message);}}
async function action(path){msg("");document.getElementById("progress").textContent=path==="/api/auto"?"选择文件夹后将自动定位与分割，首次可能数分钟，请耐心等待…":"请在系统弹窗中选择文件夹…";for(const b of document.querySelectorAll("button"))b.disabled=true;try{const d=await api(path,{});await refresh();if(d.n_unprompted!==undefined)msg("草稿已生成：无提示 "+d.n_unprompted+"，四标记 "+d.n_four_marks+"，两标记 "+d.n_two_marks+"；请点“开始 / 继续审查”。");}catch(e){msg(e.message);}finally{document.getElementById("progress").textContent="";for(const b of document.querySelectorAll("button"))b.disabled=false;}}
async function exportJob(id){msg("");try{const p=await api("/api/pick-export",{});if(!p.path)return;const d=await api("/api/export",{id,path:p.path});msg("已导出 "+d.n_exported+" 张（其中人工微调 "+d.n_edited+" 张）。导出位置：\n"+d.out_dir);}catch(e){msg(e.message);}}
async function modelStatus(){try{const d=await api("/api/model");const has=!!d.available;for(const id of ["auto","check"]){document.getElementById(id).style.display=has?"":"none";}document.getElementById("modelinfo").textContent=has?"已带定位器与 MedSAM2；CPU 也能运行，CUDA 可用时自动加速。":"当前是仅审查版：可以导入已有标注，但不能自动出草稿。";}catch(e){}}
document.getElementById("import").onclick=()=>action("/api/import");document.getElementById("auto").onclick=()=>action("/api/auto");document.getElementById("ws").onclick=()=>action("/api/workspace");
document.getElementById("check").onclick=async()=>{msg("");document.getElementById("progress").textContent="正在实际加载模型，首次可能需要几分钟…";for(const b of document.querySelectorAll("button"))b.disabled=true;try{const d=await api("/api/model-check",{});msg(d.message+" torch="+d.torch+"，device="+d.device+"，CUDA="+d.cuda_available);}catch(e){msg(e.message);}finally{document.getElementById("progress").textContent="";for(const b of document.querySelectorAll("button"))b.disabled=false;}};
refresh();modelStatus();
</script></body></html>'''


def make_server(workspace=None, port=0):
    app = App(workspace_path(workspace))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def body(self, status, data, content_type):
            data = data if isinstance(data, bytes) else data.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def reply(self, status, doc):
            self.body(status, json.dumps(doc, ensure_ascii=False), "application/json; charset=utf-8")

        def gate(self, write=False):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.reply(403, {"error": "仅本机访问。"})
                return None
            if not secrets.compare_digest(q.get("token", [""])[0], app.token):
                self.reply(403, {"error": "访问令牌无效，请从应用启动页进入。"})
                return None
            if write and not secrets.compare_digest(self.headers.get("X-Review-Token", ""), app.token):
                self.reply(403, {"error": "禁止写入。"})
                return None
            return u, q

        def do_GET(self):
            try:
                if self.path.startswith("/review/"):
                    self.proxy_review()
                    return
                auth = self.gate()
                if not auth:
                    return
                u, _ = auth
                if u.path == "/":
                    self.body(200, PAGE, "text/html; charset=utf-8")
                elif u.path == "/api/model":
                    try:
                        from . import auto_annotate
                        self.reply(200, auto_annotate.model_status())
                    except ImportError:
                        self.reply(200, {"available": False, "mode": "review-only",
                                         "message": "此包不含预标注模型"})
                elif u.path == "/api/jobs":
                    jobs = list_jobs(app.workspace)
                    self.reply(200, {"jobs": [public_job(j, app.workspace) for j in jobs],
                                     "current_job": read_json(app.workspace / "workspace.json", {}).get("current_job")})
                else:
                    self.reply(404, {"error": "没有这个页面。"})
            except (ValueError, OSError, KeyError) as exc:
                self.reply(400, {"error": str(exc)})

        def proxy_review(self):
            """代理终审页：浏览器的 token 是工作台 token，不暴露内部审查 token。"""
            import urllib.request
            import urllib.error
            u = urlparse(self.path)
            parts = u.path.split("/")
            if len(parts) < 3:
                self.reply(400, {"error": "任务路径无效。"})
                return
            job_id = parts[2]
            rest = "/" + "/".join(parts[3:])
            server = app.review_server(job_id)
            query = parse_qs(u.query)
            auth = self.gate(write=self.command == "POST")
            if not auth:
                return
            # 当前终审以 ?id=... 为图索引，不改变 API 格式。
            inner_query = []
            for k, values in query.items():
                if k != "token":
                    inner_query.extend((k, v) for v in values)
            from urllib.parse import urlencode
            url = f"http://127.0.0.1:{server.server_port}{rest}"
            if inner_query:
                url += "?" + urlencode(inner_query)
            url += ("&" if inner_query else "?") + "token=" + quote(server.review_token)
            data = None
            headers = {"Host": f"127.0.0.1:{server.server_port}"}
            if self.command == "POST":
                data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                headers.update({"Content-Type": "application/json", "X-Review-Token": server.review_token})
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=120) as resp:
                    self.body(resp.status, resp.read(), resp.headers.get("Content-Type", "application/octet-stream"))
            except urllib.error.HTTPError as exc:
                self.body(exc.code, exc.read(), exc.headers.get("Content-Type", "application/json"))

        def do_POST(self):
            try:
                if self.path.startswith("/review/"):
                    self.proxy_review()
                    return
                auth = self.gate(write=True)
                if not auth:
                    return
                u, _ = auth
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                if u.path == "/api/import":
                    picked = choose_folder()
                    if not picked:
                        self.reply(200, {"cancelled": True})
                        return
                    job = create_job(app.workspace, Path(picked))
                    self.reply(200, {"job": public_job(job, app.workspace)})
                elif u.path == "/api/workspace":
                    picked = choose_folder(str(app.workspace.parent))
                    if picked:
                        app.workspace = init_workspace(Path(picked))
                    self.reply(200, {"cancelled": not bool(picked)})
                elif u.path == "/api/auto":
                    from . import auto_annotate
                    if not auto_annotate.model_status()["available"]:
                        raise ValueError("此包没有预标注模型；请使用完整预标注包，或导入已有标注。")
                    picked = choose_folder()
                    if not picked:
                        self.reply(200, {"cancelled": True}); return
                    # 源目录只读：软链接让现有流水线把输出落在任务工作区。
                    source = Path(picked).expanduser().resolve()
                    job_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
                    job = {"id": job_id, "schema_version": SCHEMA_VERSION, "name": source.name[:100],
                           "kind": "auto", "created_at": now(), "updated_at": now()}
                    write_json(app.workspace / "jobs" / job_id / "job.json", job)
                    config = read_json(app.workspace / "workspace.json", {})
                    config.setdefault("jobs", []).append(job_id); config["current_job"] = job_id
                    write_json(app.workspace / "workspace.json", config)
                    log = auto_annotate.generate_drafts(source, app.workspace, job)
                    job["auto_result"] = log; refresh_job(job, app.workspace); job["updated_at"] = now()
                    write_json(app.workspace / "jobs" / job["id"] / "job.json", job)
                    self.reply(200, {"job": public_job(job, app.workspace), **log})
                elif u.path == "/api/model-check":
                    try:
                        from . import auto_annotate
                        self.reply(200, auto_annotate.self_test())
                    except ImportError:
                        raise ValueError("此包不含预标注模型，无法做模型自检。")
                elif u.path == "/api/pick-export":
                    self.reply(200, {"path": choose_folder()})
                elif u.path == "/api/export":
                    log = app.export(str(payload.get("id") or ""), Path(str(payload.get("path") or "")))
                    self.reply(200, log)
                else:
                    self.reply(404, {"error": "没有这个接口。"})
            except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
                self.reply(400, {"error": str(exc)})

        do_PUT = do_POST

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.app = app
    return server, f"http://127.0.0.1:{server.server_port}/?token={quote(app.token)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server, url = make_server(args.workspace, args.port)
    try:
        print(url, flush=True)
        print("US-Copilot portable review started. Close this window to exit; saved edits are kept.", flush=True)
        if not args.no_browser:
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.app.close()
        server.server_close()


if __name__ == "__main__":
    main()
