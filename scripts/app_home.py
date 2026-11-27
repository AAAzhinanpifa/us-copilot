"""本机使用页：一次加入多个文件夹，列出各组计数。

只调用现有 `folder-pipeline`（不带 --segment，不改原图）。
两标记按规格不在这里让人拉框；机器出框仍是流水线里尚未接入的一步。
仅监听 127.0.0.1。
用法：python scripts/app_home.py [--root data/_qc/folder_pipeline] [--port 8768]
"""
import argparse
import atexit
import json
import os
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core.pipeline_review import list_folder_reports  # noqa: E402

DEFAULT_REPORT_ROOT = ROOT / "data" / "_qc" / "folder_pipeline"

PAGE = r"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>US-Copilot</title>
<style>
:root { --ink:#221e1a; --paper:#f6f4f0; --line:#e2ddd6; --muted:#6f6862; }
* { box-sizing:border-box; }
body { margin:0; background:var(--paper); color:var(--ink);
  font:14px/1.4 "Iowan Old Style", Palatino, "Songti SC", serif; }
header { display:flex; align-items:baseline; gap:16px; padding:14px 22px; border-bottom:1px solid var(--line); }
header b { font-size:16px; font-weight:500; }
#progress { color:var(--muted); }
button { font:inherit; background:transparent; border:1px solid var(--ink); padding:4px 10px; cursor:pointer; }
button:disabled { opacity:.4; }
table { width:100%; border-collapse:collapse; }
th, td { text-align:left; padding:7px 12px 7px 0; border-bottom:1px solid var(--line); }
th { color:var(--muted); font-weight:500; font-size:12px; }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; width:4.5em; }
.name { padding-left:22px; }
.empty { color:var(--muted); padding:16px 22px; }
</style></head><body>
<header>
  <b>US-Copilot</b>
  <button id="add" type="button">加入文件夹</button>
  <span id="progress"></span>
</header>
<table>
  <thead><tr>
    <th class="name">文件夹</th><th class="n">张</th><th class="n">四标记</th>
    <th class="n">两标记</th><th class="n">排除</th><th class="n">复核</th><th>状态</th>
  </tr></thead>
  <tbody id="rows"></tbody>
</table>
<script>
const token=new URLSearchParams(location.search).get("token");
async function api(path, body){
  const r=await fetch(path+(path.includes("?")?"&":"?")+"token="+encodeURIComponent(token),{
    method:body?"POST":"GET",
    headers:body?{"Content-Type":"application/json","X-Review-Token":token}:{},
    body:body?JSON.stringify(body):undefined});
  const d=await r.json();
  if(!r.ok) throw Error(d.error||"失败");
  return d;
}
function cell(tr, text, cls){
  const td=document.createElement("td");
  if(cls) td.className=cls;
  td.textContent=text;
  tr.appendChild(td);
}
function render(cases){
  const body=document.getElementById("rows");
  body.replaceChildren();
  if(!cases.length){
    const tr=document.createElement("tr");
    const td=document.createElement("td");
    td.colSpan=7; td.className="empty"; td.textContent="还没有文件夹。";
    tr.appendChild(td); body.appendChild(tr); return;
  }
  cases.forEach(c=>{
    const tr=document.createElement("tr");
    cell(tr, c.folder_id, "name");
    cell(tr, c.n_input, "n");
    cell(tr, c.n_four_marks, "n");
    cell(tr, c.n_two_marks, "n");
    cell(tr, c.n_excluded_color, "n");
    cell(tr, c.n_needs_review, "n");
    cell(tr, c.status_label||"—");
    body.appendChild(tr);
  });
}
async function refresh(){
  try{
    render((await api("/api/cases")).cases);
    const job=await api("/api/job");
    const progress=document.getElementById("progress");
    const add=document.getElementById("add");
    add.disabled=job.state==="running";
    if(job.state==="running"){
      progress.textContent=(job.index||1)+"/"+(job.total||1)+"  "+(job.folder_name||"");
      setTimeout(refresh, 800);
    }else if(job.state==="failed"){
      progress.textContent="有文件夹没写完";
    }else{
      progress.textContent="";
    }
  }catch(e){
    document.getElementById("progress").textContent=e.message;
  }
}
document.getElementById("add").onclick=async()=>{
  try{
    const picked=await api("/api/pick",{});
    if(!picked.folders.length) return;
    await api("/api/run",{folders:picked.folders});
    refresh();
  }catch(e){
    document.getElementById("progress").textContent=e.message;
  }
};
refresh();
</script></body></html>"""

STATUS_LABEL = {
    "completed": "四标记草稿",
    "two_marks_pending": "两标记",
    "human_box_ready": "两标记",
    "needs_review": "待复核",
    "no_twin": "无孪生",
    "needs_final_review": "待终审",
}


def explain(row: dict) -> tuple[str, str]:
    """短状态。两标记不要求人先拉框，人只在全部草稿出来后统一终审。"""
    status = row.get("status") or ""
    if status in ("two_marks_pending", "human_box_ready"):
        return "later", "两标记"
    if int(row.get("n_unprompted_needs_final_review") or 0) or status == "needs_final_review":
        return "person", "待终审"
    if status == "needs_review" or int(row.get("n_needs_review") or 0):
        return "person", "待复核"
    if status == "no_twin":
        return "later", "无孪生"
    if status == "completed":
        return "later", "四标记草稿"
    if not status:
        return "later", "—"
    return "later", STATUS_LABEL.get(status, status)


def cases(report_root: Path) -> list[dict]:
    rows = []
    for row in list_folder_reports(report_root):
        kind, text = explain(row)
        rows.append({
            **row,
            "status_label": STATUS_LABEL.get(row.get("status"), row.get("status") or "—"),
            "next_kind": kind,
            "next_text": text,
        })
    rows.sort(key=lambda r: (r["next_kind"] != "person", r.get("folder_id") or ""))
    return rows


class _Runner:
    def __init__(self, report_root: Path):
        self.report_root = report_root
        self.lock = threading.Lock()
        self.job = {"state": "idle", "folder": "", "folder_name": "", "command": [],
                    "lines": [], "returncode": None, "index": 0, "total": 0,
                    "commands": []}
        self.review = {"proc": None, "url": None}
        atexit.register(self.close)

    def close(self):
        proc = self.review.get("proc")
        if proc is not None and proc.poll() is None:
            proc.terminate()
        with self.lock:
            # 当前没有单独留 job 进程句柄；读线程结束时进程已退出。
            pass

    def snapshot(self) -> dict:
        with self.lock:
            lines = list(self.job["lines"])
            return {
                "state": self.job["state"],
                "folder": self.job["folder"],
                "folder_name": self.job["folder_name"],
                "index": self.job["index"],
                "total": self.job["total"],
                "command": list(self.job["command"]),
                "commands": list(self.job["commands"]),
                "returncode": self.job["returncode"],
                "tail": "\n".join(lines[-40:]),
            }

    def start(self, folders: list[Path]) -> None:
        folders = [Path(p).expanduser().resolve() for p in folders]
        missing = [str(p) for p in folders if not p.is_dir()]
        usable = [p for p in folders if p.is_dir()]
        if not usable:
            raise ValueError("没有可用的文件夹")
        commands = [self._command(p) for p in usable]
        with self.lock:
            if self.job["state"] == "running":
                raise RuntimeError("上一批还在写")
            self.job = {"state": "running", "folder": str(usable[0]),
                        "folder_name": usable[0].name, "command": commands[0],
                        "commands": commands, "lines": [], "returncode": None,
                        "index": 1, "total": len(usable)}
            if missing:
                self.job["lines"].append("跳过不存在的文件夹：" + "、".join(Path(p).name for p in missing))
        threading.Thread(target=self._drain, args=(usable,), daemon=True).start()

    def _command(self, folder: Path) -> list[str]:
        command = [sys.executable, "-m", "us_copilot_core.cli", "folder-pipeline",
                   str(folder), "--out", str(self.report_root)]
        if "--segment" in command:
            raise RuntimeError("使用页不能带 --segment")
        return command

    def _drain(self, folders: list[Path]) -> None:
        failed = 0
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONUNBUFFERED"] = "1"
        for index, folder in enumerate(folders, start=1):
            command = self._command(folder)
            with self.lock:
                self.job["folder"] = str(folder)
                self.job["folder_name"] = folder.name
                self.job["command"] = command
                self.job["index"] = index
            try:
                proc = subprocess.Popen(
                    command, cwd=str(ROOT), env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            except OSError as exc:
                failed += 1
                with self.lock:
                    self.job["lines"].append(f"{folder.name} 没能启动：{exc}")
                continue
            assert proc.stdout is not None
            for line in proc.stdout:
                with self.lock:
                    self.job["lines"].append(line.rstrip("\n"))
                    if len(self.job["lines"]) > 400:
                        self.job["lines"] = self.job["lines"][-400:]
            if proc.wait() != 0:
                failed += 1
        with self.lock:
            self.job["returncode"] = failed
            self.job["state"] = "failed" if failed else "done"

    def _read(self, proc: subprocess.Popen) -> None:
        del proc

    def open_review(self, folder_dir: str) -> str:
        proc = self.review.get("proc")
        url = self.review.get("url")
        if proc is not None and proc.poll() is None and url:
            return _with_dir(url, folder_dir)
        port = _free_port(8767)
        log_dir = Path.home() / "Library" / "Logs" / "US-Copilot"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "review.log"
        log = open(log_path, "w", encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "pipeline_review.py"),
             "--root", str(self.report_root), "--port", str(port)],
            cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        url = ""
        for _ in range(50):
            if proc.poll() is not None:
                break
            text = log_path.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                if line.startswith("http://127.0.0.1:"):
                    url = line.strip()
                    break
            if url:
                break
            threading.Event().wait(0.1)
        if not url:
            proc.terminate()
            raise RuntimeError(f"查看页没有启动。日志：{log_path}")
        self.review = {"proc": proc, "url": url}
        return _with_dir(url, folder_dir)


def _with_dir(url: str, folder_dir: str) -> str:
    if not folder_dir:
        return url
    return url + "&dir=" + quote(folder_dir)


def _free_port(start: int) -> int:
    import socket
    for port in range(start, start + 8):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("8767 起的端口都被占用")


_PICK_SCRIPT = r'''
use framework "AppKit"
use scripting additions
set panel to current application's NSOpenPanel's openPanel()
tell panel
  setCanChooseFiles_(false)
  setCanChooseDirectories_(true)
  setAllowsMultipleSelection_(true)
  setPrompt_("加入")
  setMessage_("选择患者文件夹，可以一次多选。")
end tell
set code to panel's runModal() as integer
if code is 0 then error "cancel"
set out to ""
repeat with u in panel's URLs()
  set out to out & (u's |path|() as text) & linefeed
end repeat
return out
'''


def _pick_folders() -> list[str]:
    try:
        out = subprocess.check_output(
            ["/usr/bin/osascript", "-"], input=_PICK_SCRIPT, text=True, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as exc:
        raise ValueError("没有选择文件夹") from exc
    folders = []
    for line in out.splitlines():
        line = line.strip().rstrip("/")
        if line:
            folders.append(str(Path(line).resolve()))
    if not folders:
        raise ValueError("没有选择文件夹")
    return folders


def make_server(report_root: Path, port: int = 8768):
    token = secrets.token_urlsafe(24)
    report_root = Path(report_root).resolve()
    runner = _Runner(report_root)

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
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.json(403, {"error": "仅本机"})
                return None
            if not secrets.compare_digest(query.get("token", [""])[0], token):
                self.json(403, {"error": "令牌不对"})
                return None
            return parsed, query

        def do_GET(self):
            auth = self.gate()
            if auth is None:
                return
            parsed, _ = auth
            try:
                if parsed.path == "/":
                    self.send_body(200, PAGE, "text/html; charset=utf-8")
                elif parsed.path == "/api/cases":
                    self.json(200, {"cases": cases(report_root)})
                elif parsed.path == "/api/job":
                    self.json(200, runner.snapshot())
                else:
                    self.json(404, {"error": "没有这个页面"})
            except (OSError, ValueError) as exc:
                self.json(400, {"error": str(exc)})

        def do_POST(self):
            auth = self.gate()
            if auth is None:
                return
            parsed, _ = auth
            if not secrets.compare_digest(self.headers.get("X-Review-Token", ""), token):
                self.json(403, {"error": "禁止写入"})
                return
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                if parsed.path == "/api/pick":
                    self.json(200, {"folders": _pick_folders()})
                elif parsed.path == "/api/run":
                    raw = payload.get("folders")
                    if raw is None and payload.get("folder"):
                        raw = [payload.get("folder")]
                    if not isinstance(raw, list) or not raw:
                        raise ValueError("没有文件夹")
                    runner.start(raw)
                    snap = runner.snapshot()
                    self.json(200, {"state": "running", "command": snap["command"],
                                    "total": snap["total"]})
                elif parsed.path == "/api/open-review":
                    folder_dir = str(payload.get("dir") or "")
                    if folder_dir and Path(folder_dir).name != folder_dir:
                        raise ValueError("非法的报告目录名")
                    self.json(200, {"url": runner.open_review(folder_dir)})
                else:
                    self.json(404, {"error": "没有这个接口"})
            except RuntimeError as exc:
                self.json(409, {"error": str(exc)})
            except (KeyError, ValueError, OSError, json.JSONDecodeError) as exc:
                self.json(400, {"error": str(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    return server, f"http://127.0.0.1:{server.server_port}/?token={token}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    server, url = make_server(args.root, args.port)
    print(url, flush=True)
    print(f"报告来自 {args.root}。一次可加入多个文件夹。Ctrl+C 结束。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
