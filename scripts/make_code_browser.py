"""生成单文件 HTML 代码浏览器：目录树 + 语法高亮 + 全文搜索。

用法： python scripts/make_code_browser.py <输出路径>
"""
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [
    ("us_copilot_core", "核心层 core（纯函数，不知道适配器存在）", [".py"]),
    ("mcp_server", "适配器 MCP（12 个工具）", [".py"]),
    ("skill", "适配器 Skill（手册 + 细则 + 自检）", [".md", ".py"]),
    ("scripts", "工具脚本", [".py"]),
    ("tests", "回归测试（合成数据，不碰真实影像）", [".py"]),
    ("ROOT", "项目根文档", [".md", ".txt"]),
]

# 简易高亮（Python / Markdown）
PY_RULES = [
    (r"#.*$", "cmt"),
    (r'"""[\s\S]*?"""', "str"),
    (r"'''[\s\S]*?'''", "str"),
    (r'(?<![\w"])(["\'])(?:\\.|(?!\1).)*\1', "str"),
    (r"\b(def|class|return|if|elif|else|for|while|try|except|finally|with|as|import|from|raise|yield|lambda|pass|break|continue|assert|global|nonlocal|async|await|in|is|not|and|or)\b", "kw"),
    (r"\b(True|False|None|self|cls)\b", "kw2"),
    (r"\b(\d+\.?\d*)\b", "num"),
    (r"@\w+", "dec"),
    (r"\b([A-Za-z_]\w*)(?=\()", "fn"),
]


def esc(s: str) -> str:
    return html.escape(s)


def highlight_py(code: str) -> str:
    out = []
    pos = 0
    # 先切分：注释/字符串整体保留，其余按规则
    pattern = re.compile(r'(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|#[^\n]*)')
    for m in pattern.finditer(code):
        seg = code[pos:m.start()]
        out.append(_hl_code(seg))
        tok = m.group(0)
        cls = "cmt" if tok.startswith("#") else "str"
        out.append(f'<span class="{cls}">{esc(tok)}</span>')
        pos = m.end()
    out.append(_hl_code(code[pos:]))
    return "".join(out)


def _hl_code(seg: str) -> str:
    if not seg:
        return ""
    # 转义后再做标记，避免破坏标签
    s = esc(seg)
    for pat, cls in PY_RULES[2:]:  # 跳过注释/字符串规则
        s = re.sub(pat, lambda m, c=cls: f'\x00{m.group(0)}\x01{c}', s)
    # 还原标记
    s = re.sub(r"\x00(.*?)\x01(\w+)", lambda m: f'<span class="{m.group(2)}">{m.group(1)}</span>', s)
    return s


def highlight_md(code: str) -> str:
    lines = []
    for ln in code.split("\n"):
        e = esc(ln)
        if re.match(r"^#{1,6} ", ln):
            e = f'<span class="kw">{e}</span>'
        elif ln.startswith("```"):
            e = f'<span class="cmt">{e}</span>'
        lines.append(e)
    return "\n".join(lines)


def collect():
    files = []
    for group, label, exts in GROUPS:
        base = ROOT if group == "ROOT" else ROOT / group
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_dir() or "__pycache__" in p.parts or p.suffix not in exts:
                continue
            if group == "ROOT" and p.parent != ROOT:
                continue
            rel = p.relative_to(ROOT).as_posix()
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            files.append({
                "path": rel,
                "group": label,
                "lines": len(text.splitlines()),
                "code": text,
            })
    return files


def build(files, out_path: Path, stamp: str):
    total = sum(f["lines"] for f in files)
    data = json.dumps([{k: v for k, v in f.items()} for f in files], ensure_ascii=False)

    rows = []
    cur_group = None
    for i, f in enumerate(files):
        if f["group"] != cur_group:
            cur_group = f["group"]
            rows.append(f'<div class="grouphdr">{esc(cur_group)}</div>')
        rows.append(
            f'<a class="filerow" data-i="{i}" href="#f{i}">{esc(f["path"])}'
            f'<span class="ln">{f["lines"]}</span></a>'
        )

    # 预渲染每个文件（性能与搜索都可控）
    blocks = []
    for i, f in enumerate(files):
        code = f["code"]
        body = highlight_md(code) if f["path"].endswith(".md") else highlight_py(code)
        blocks.append(
            f'<section class="file" id="f{i}"><div class="fhead">'
            f'<span class="fpath">{esc(f["path"])}</span>'
            f'<span class="fmeta">{f["lines"]} 行</span></div>'
            f'<pre><code>{body}</code></pre></section>'
        )

    tpl = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>US-Copilot 代码包 · {stamp}</title>
<style>
:root {{
  --bg:#fbfbfa; --panel:#fff; --line:#e5e5e2; --txt:#1f2328;
  --muted:#6b7280; --accent:#0f766e; --kw:#0b6bcb; --kw2:#8250df;
  --str:#0a7d4f; --cmt:#8a8f98; --num:#b45309; --fn:#953800; --dec:#7c5cff;
  --hover:#f1f5f4;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--txt);
  font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans SC",sans-serif; }}
header {{ position:sticky; top:0; z-index:10; background:var(--panel);
  border-bottom:1px solid var(--line); padding:12px 20px; display:flex;
  align-items:center; gap:16px; flex-wrap:wrap; }}
h1 {{ font-size:15px; margin:0; font-weight:650; letter-spacing:.2px; }}
.stats {{ color:var(--muted); font-size:12.5px; }}
.search {{ margin-left:auto; display:flex; gap:8px; align-items:center; }}
.search input {{ width:280px; padding:7px 11px; border:1px solid var(--line);
  border-radius:7px; font-size:13px; background:var(--bg); color:var(--txt); }}
.search input:focus {{ outline:none; border-color:var(--accent); background:#fff; }}
.hint {{ color:var(--muted); font-size:12px; }}
.layout {{ display:grid; grid-template-columns:330px 1fr; min-height:calc(100vh - 57px); }}
nav {{ border-right:1px solid var(--line); background:var(--panel); padding:10px 0;
  overflow-y:auto; max-height:calc(100vh - 57px); position:sticky; top:57px; }}
.grouphdr {{ padding:12px 16px 6px; font-size:11.5px; color:var(--muted);
  text-transform:none; letter-spacing:.3px; font-weight:600; }}
.filerow {{ display:flex; justify-content:space-between; gap:10px; padding:5px 16px;
  color:var(--txt); text-decoration:none; font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
  font-size:12.5px; border-left:2px solid transparent; }}
.filerow:hover {{ background:var(--hover); }}
.filerow.on {{ background:var(--hover); border-left-color:var(--accent); font-weight:600; }}
.ln {{ color:var(--muted); font-size:11px; flex-shrink:0; }}
main {{ padding:0 0 60px; overflow-x:auto; }}
.file {{ margin:0; border-bottom:1px solid var(--line); }}
.file.hidden {{ display:none; }}
.fhead {{ position:sticky; top:57px; background:rgba(251,251,250,.96);
  backdrop-filter:blur(6px); padding:9px 20px; border-bottom:1px solid var(--line);
  display:flex; justify-content:space-between; align-items:center;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12.5px;
  z-index:5; }}
.fpath {{ color:var(--accent); font-weight:600; }}
.fmeta {{ color:var(--muted); font-size:11.5px; }}
pre {{ margin:0; padding:14px 20px 22px; overflow-x:auto;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
  font-size:12.5px; line-height:1.65; tab-size:4; }}
code {{ white-space:pre; }}
.cmt {{ color:var(--cmt); font-style:italic; }}
.str {{ color:var(--str); }}
.kw {{ color:var(--kw); font-weight:600; }}
.kw2 {{ color:var(--kw2); }}
.num {{ color:var(--num); }}
.fn {{ color:var(--fn); }}
.dec {{ color:var(--dec); }}
mark {{ background:#fff3a3; padding:0 1px; border-radius:2px; }}
.empty {{ padding:40px 20px; color:var(--muted); }}
@media (max-width:820px) {{
  .layout {{ grid-template-columns:1fr; }}
  nav {{ position:static; max-height:none; border-right:none; border-bottom:1px solid var(--line); }}
  .search input {{ width:180px; }}
}}
</style></head>
<body>
<header>
  <h1>US-Copilot 代码包</h1>
  <span class="stats">{len(files)} 个文件 · {total:,} 行 · {stamp}</span>
  <div class="search">
    <input id="q" placeholder="搜索代码…（回车跳到首个匹配）" autocomplete="off">
    <span class="hint" id="cnt"></span>
  </div>
</header>
<div class="layout">
  <nav id="nav">{''.join(rows)}</nav>
  <main id="main">{''.join(blocks)}</main>
</div>
<script>
const DATA = {data};
const nav = document.getElementById('nav');
const main = document.getElementById('main');
const q = document.getElementById('q');
const cnt = document.getElementById('cnt');
let marked = [];

// 目录点击：显示该文件，隐藏其他
nav.addEventListener('click', e => {{
  const a = e.target.closest('.filerow');
  if (!a) return;
  e.preventDefault();
  const i = a.dataset.i;
  nav.querySelectorAll('.filerow').forEach(x => x.classList.toggle('on', x.dataset.i === i));
  main.querySelectorAll('.file').forEach(s => s.classList.toggle('hidden', s.id !== 'f' + i));
  clearMarks();
  history.replaceState(null, '', '#f' + i);
  window.scrollTo({{top: 0}});
}});

function clearMarks() {{
  main.querySelectorAll('mark').forEach(m => {{
    const t = document.createTextNode(m.textContent);
    m.replaceWith(t);
  }});
  // 还原后需要重新合并文本节点，简化处理：整块重渲染代价高，这里只处理单文件视图
}}

function escRe(s) {{ return s.replace(/[.*+?^${{}}()|[\\]\\\\]/g, '\\\\$&'); }}

function runSearch() {{
  const term = q.value.trim();
  marked.forEach(m => m.replaceWith(document.createTextNode(m.textContent)));
  marked = [];
  if (!term) {{ cnt.textContent = ''; showAll(); return; }}

  const re = new RegExp(escRe(term), 'gi');
  let hits = 0, hitFiles = [];
  main.querySelectorAll('.file code').forEach((code, idx) => {{
    // 只在纯文本节点的层面做，避免破坏 span 结构：用虚拟检测
    const raw = DATA[idx].code;
    const n = (raw.match(re) || []).length;
    if (n > 0) {{ hits += n; hitFiles.push(idx); }}
  }});
  cnt.textContent = hits ? `${{hits}} 处 / ${{hitFiles.length}} 文件` : '无匹配';
  // 只显示含匹配的文件
  main.querySelectorAll('.file').forEach(s => {{
    const i = +s.id.slice(1);
    s.classList.toggle('hidden', !hitFiles.includes(i));
  }});
  nav.querySelectorAll('.filerow').forEach(a => {{
    a.classList.toggle('on', hitFiles.includes(+a.dataset.i));
  }});
}}

function showAll() {{
  main.querySelectorAll('.file').forEach(s => s.classList.remove('hidden'));
  nav.querySelectorAll('.filerow').forEach(a => a.classList.remove('on'));
}}

q.addEventListener('input', runSearch);
q.addEventListener('keydown', e => {{
  if (e.key === 'Enter') {{
    const first = main.querySelector('.file:not(.hidden)');
    if (first) first.scrollIntoView({{behavior:'smooth'}});
  }}
}});

// 初始：显示第一个文件
if (location.hash) {{
  const i = location.hash.replace('#f','');
  const a = nav.querySelector(`.filerow[data-i="${{i}}"]`);
  if (a) a.click();
}} else {{
  const a = nav.querySelector('.filerow');
  if (a) a.click();
}}
</script>
</body></html>"""
    out_path.write_text(tpl, encoding="utf-8")
    return len(files), total


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_code_browser.html"
    files = collect()
    n, total = build(files, out, "2026-11-03")
    print(f"已生成 {out}")
    print(f"{n} 个文件 · {total} 行 · {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
