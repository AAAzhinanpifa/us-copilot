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
from us_copilot_core import review_shapes  # noqa: E402

DEFAULT_REPORT_ROOT = ROOT / "data" / "_qc" / "trial_15_v3"
DEFAULT_VERDICTS = ROOT / "data" / "_qc" / "review_verdicts.json"
DEFAULT_CACHE_ROOT = ROOT / "data" / "_qc" / "review_cache"
VERDICTS = ("usable", "unusable", "unsure", "no_lesion", "redraw", "edited")
MAX_SIDE = 1400
JPEG_QUALITY = 88
LINE_ALPHA = 0.5             # 半透明叠加：线下的病灶仍可见
BOX_COLOR = (30, 110, 240)      # 橙色（BGR）＝机器候选框
POLY_COLOR = (80, 170, 40)      # 绿色（BGR）＝草稿轮廓
DEFAULT_SANDBOX = ROOT / "data" / "_qc" / "reviewed_export"   # 人工标注沙箱，绝不写患者目录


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
                         "name": Path(key).name, "score": None, "group": "untwin",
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
    by_image = {k: v for k, v in by_image.items() if k not in excluded_keys}
    _twin_entries(root, by_image, excluded_bright, excluded_names)
    items = sorted(by_image.values(), key=lambda e: (e["pid"], e["name"], e["image"]))
    if count_out is not None:
        count_out["n_excluded_bright"] = len(excluded_keys)
    return items


def _twin_entries(root: Path, by_image: dict, excluded_bright, excluded_names) -> None:
    """把有孪生图（四标记复用医生框 / 两标记机器框）并进审查列表，group=twin。

    这些是 clean_twin 无十字帧，已有成型标注（医生框分割或机器框），进编辑器审。
    已存在于无孪生候选中的图不重复。
    """
    for rp in sorted(root.glob("P*/report.json")):
        rep = _read_json(rp, {})
        pid = rp.parent.name
        for key in ("four_marks_drafts", "two_marks_pending"):
            for it in rep.get(key, []):
                img = it.get("clean_twin")
                if not img:
                    continue
                k = str(Path(img).resolve())
                if k in by_image or k in excluded_bright or (pid, Path(k).name) in excluded_names:
                    continue
                mb = it.get("machine_box") or {}
                box = it.get("box") or mb.get("box")
                entry = {"id": k, "image": k, "pid": pid, "name": Path(k).name,
                         "score": mb.get("score"), "group": "twin",
                         "candidates": ([{"box": box, "score": mb.get("score"),
                                          "state": "twin"}] if box else []),
                         "json_path": it.get("json_path"), "states": ["twin"]}
                by_image[k] = entry


def item_shapes(it: dict) -> list[dict]:
    """按需解析该图对应的 labelme JSON 轮廓（/image 时才读，避免每次请求扫全量）。"""
    return _shapes_of(it.get("json_path"))


def rejected_of(verdicts: dict, image_id: str) -> list[int]:
    """该图被人工取消的候选框序号（0-based）；只在判定库留痕，不删患者 JSON。"""
    v = verdicts.get(image_id)
    if not isinstance(v, dict):
        return []
    raw = v.get("rejected_boxes") or []
    return sorted({int(i) for i in raw if isinstance(i, int) and i >= 0})


def toggle_rejected(verdicts: dict, image_id: str, index: int) -> list[int]:
    """切换某个候选框的取消状态；返回更新后的序号列表。"""
    cur = set(rejected_of(verdicts, image_id))
    if index in cur:
        cur.discard(index)
    else:
        cur.add(index)
    v = verdicts.setdefault(image_id, {})
    v["rejected_boxes"] = sorted(cur)
    v["at"] = datetime.now().isoformat(timespec="seconds")
    return sorted(cur)


def sandbox_json_path(it: dict, sandbox_root) -> Path:
    """该图人工标注在沙箱里的 JSON 路径（不写患者目录）。"""
    return Path(sandbox_root) / it["pid"] / f"{Path(it['name']).stem}.json"


def save_sandbox(it: dict, shapes: list[dict], sandbox_root) -> Path:
    """把人工标注（轮廓顶点，原图坐标）写进沙箱 labelme JSON。"""
    out = sandbox_json_path(it, sandbox_root)
    im = cv2.imread(str(it["image"]))
    h, w = (im.shape[0], im.shape[1]) if im is not None else (0, 0)
    doc = {"version": "5.0.1", "flags": {}, "shapes": shapes,
           "imagePath": it["name"], "imageData": None,
           "imageHeight": h, "imageWidth": w,
           "_source": "review_editor", "_pid": it["pid"]}
    _write_json_atomic(out, doc)
    return out


def export_reviewed(report_root, verdicts_path, sandbox_root, out_dir) -> dict:
    """导出全部 usable/edited 的图（图片+JSON）到 out_dir；edited 用沙箱版，usable 用原图扣 rejected+嵌套修正。"""
    items = collect_items(report_root)
    verdicts = load_verdicts(verdicts_path)
    out_dir = Path(out_dir)
    n_exported = n_edited = n_no_lesion = 0
    for it in items:
        v = verdicts.get(it["id"])
        state = v.get("verdict") if isinstance(v, dict) else None
        if state == "no_lesion":
            n_no_lesion += 1
            continue
        if state not in ("usable", "edited"):
            continue
        sj = sandbox_json_path(it, sandbox_root)
        if state == "edited" and sj.exists():
            doc = _read_json(sj, {})
            n_edited += 1
        else:
            im = cv2.imread(str(it["image"]))
            h, w = (im.shape[0], im.shape[1]) if im is not None else (800, 1000)
            raw = _shapes_of(it.get("json_path"))
            shapes, _ = review_shapes.process_shapes(raw, rejected_of(verdicts, it["id"]), (h, w))
            doc = {"version": "5.0.1", "flags": {}, "shapes": shapes,
                   "imagePath": it["name"], "imageData": None, "imageHeight": h, "imageWidth": w}
        d = out_dir / it["pid"]
        if not d.exists():
            d.mkdir(parents=True)
        import shutil
        shutil.copy(it["image"], d / it["name"])
        _write_json_atomic(d / f"{Path(it['name']).stem}.json", doc)
        n_exported += 1
    log = {"n_exported": n_exported, "n_edited": n_edited, "n_no_lesion": n_no_lesion,
           "out_dir": str(out_dir)}
    _write_json_atomic(Path(out_dir) / "export_log.json", log)
    return log


def _public_item(it: dict, verdicts: dict) -> dict:
    v = verdicts.get(it["id"])
    return {"id": it["id"], "image": it["image"], "pid": it["pid"], "name": it["name"],
            "score": it["score"], "verdict": v.get("verdict") if isinstance(v, dict) else None,
            "group": it.get("group", "untwin"),
            "n_boxes": len(it.get("candidates", [])),
            "rejected_boxes": rejected_of(verdicts, it["id"])}


# ---------------------------------------------------------------------------
# 叠加缓存
# ---------------------------------------------------------------------------

def _json_mtime(it: dict) -> float:
    if not it.get("json_path"):
        return 0.0
    p = Path(it["json_path"])
    return p.stat().st_mtime if p.is_file() else 0.0


def overlay_path(it: dict, cache_root) -> Path:
    # 版本戳随 rejected 签名变化：取消/恢复某个框后缓存立即失效重画。
    sig = "-".join(str(i) for i in it.get("rejected", [])) or "all"
    return Path(cache_root) / it["pid"] / f"{Path(it['name']).stem}_v4_r{sig}.jpg"


def raw_path(it: dict, cache_root) -> Path:
    return Path(cache_root) / it["pid"] / f"{Path(it['name']).stem}_raw.jpg"


def _scaled_image(it: dict) -> np.ndarray:
    """原图只读缩放（最大边 1400，不画线）；不写患者目录。"""
    image = cv2.imread(str(it["image"]), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"读不到原图: {it['image']}")
    h, w = image.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    return image


def _save_jpeg(path: Path, image: np.ndarray) -> None:
    if not path.parent.exists():
        path.parent.mkdir(parents=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise IOError(f"缓存写入失败: {path}")


def ensure_raw(it: dict, cache_root) -> Path:
    """生成（或复用）**无线原图**缩放版：<pid>/<stem>_raw.jpg（最大边 1400、q88）。"""
    out = raw_path(it, cache_root)
    src = Path(it["image"])
    if out.is_file() and src.is_file() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    _save_jpeg(out, _scaled_image(it))
    return out


def ensure_overlay(it: dict, cache_root) -> Path:
    """生成（或复用）叠加预览：橙色=全部候选框，绿色=全部 JSON 轮廓。

    线宽固定 2px（不随图像尺寸放大），画在独立 mask 上再以 alpha=0.5
    混合：**只在线覆盖的像素混合**，线下病灶仍可见；无线的像素保持原图。
    缓存存在且不比 JSON 旧就复用；版本标记 <stem>.v2 保证升级后旧粗线缓存
    被重画一次。只缩不放（最大边 1400），质量 88。
    """
    out = overlay_path(it, cache_root)
    stamp = out.with_suffix(".v2")
    if (out.is_file() and stamp.is_file()
            and out.stat().st_mtime >= _json_mtime(it)):
        return out
    original = cv2.imread(str(it["image"]), cv2.IMREAD_COLOR)
    if original is None:
        raise FileNotFoundError(f"读不到原图: {it['image']}")
    h, w = original.shape[:2]
    lines = np.zeros_like(original)
    # 被人工取消的候选框序号：只跳过叠加显示，不删患者 JSON 里的轮廓。
    rejected = set(it.get("rejected") or [])
    for ci, c in enumerate(it.get("candidates", [])):
        if ci in rejected:
            continue
        box = c.get("box")
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        cv2.rectangle(lines, (x1, y1), (x2, y2), BOX_COLOR, 2)
    shapes = it["shapes"] if "shapes" in it else item_shapes(it)
    # 候选与 shape 一一对应；先按 rejected 序号跳过，再做"甜甜圈"嵌套挖空。
    # 嵌套（大轮廓套小轮廓）在掩膜层相减，避免"标注图形内还有标注"。
    processed, nested_fixed = review_shapes.process_shapes(
        shapes, list(rejected), (h, w))
    for s in processed:
        pts = s.get("points") or []
        if len(pts) < 3:
            continue
        cv2.polylines(lines, [np.array(pts, np.int32)], True, POLY_COLOR, 2)
    if nested_fixed:
        # 在图下方提示该图做过嵌套修正（导出时落盘的是修正后的轮廓）
        it["_nested_fixed"] = True
    # 框/轮廓按原图坐标画，再与图同比例缩放，保证位置对齐
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        original = cv2.resize(original, size, interpolation=cv2.INTER_AREA)
        lines = cv2.resize(lines, size, interpolation=cv2.INTER_NEAREST)
    # 多框图在缩放后的图上画编号标签（和页面「框1/框2」按钮一一对应）。
    # 标签单独画到 original 上（不参与半透明混合），保证清晰可读。
    if len(it.get("candidates", [])) > 1:
        for ci, c in enumerate(it.get("candidates", [])):
            if ci in rejected:
                continue
            box = c.get("box")
            if not box or len(box) != 4:
                continue
            x = int(round(float(box[0]) * scale))
            y = int(round(float(box[1]) * scale))
            label = str(ci + 1)
            # 带黑底白字的圆角标签，位置贴框左上角
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            tx, ty = max(0, x), max(0, y - 6)
            cv2.rectangle(original, (tx, ty - th - 4), (tx + tw + 8, ty + 4), (0, 0, 0), -1)
            cv2.putText(original, label, (tx + 4, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2, cv2.LINE_AA)
    covered = np.any(lines > 0, axis=2)
    blended = cv2.addWeighted(original, 1 - LINE_ALPHA, lines, LINE_ALPHA, 0)
    original[covered] = blended[covered]
    _save_jpeg(out, original)
    if not stamp.exists():
        stamp.touch()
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
    # 新口径：成型标注→人判。usable=直接用；edited=人微调/重画后保存；no_lesion=无病灶(删)；
    # redraw=太差已清除待重标；unusable=笼统不可用(旧值兼容)；unsure=不确定。
    counts = {k: 0 for k in ("usable", "unusable", "unsure", "no_lesion", "redraw", "edited")}
    for it in items:
        v = verdicts.get(it["id"])
        state = v.get("verdict") if isinstance(v, dict) else None
        if state in counts:
            counts[state] += 1
    n_accept = counts["usable"] + counts["edited"]        # 可进训练集
    n_reject = counts["unusable"] + counts["no_lesion"]   # 明确不用
    n_pending_work = counts["redraw"] + counts["unsure"]  # 待定/待重标
    n_decided = n_accept + n_reject
    rate = round(n_accept / n_decided, 4) if n_decided else None
    lo, hi = wilson_interval(n_accept, n_decided)
    n_done = n_decided + counts["redraw"]                 # unsure 算已看过但待定
    return {"n_total": n_total, "n_usable": counts["usable"], "n_edited": counts["edited"],
            "n_unusable": counts["unusable"], "n_no_lesion": counts["no_lesion"],
            "n_redraw": counts["redraw"], "n_unsure": counts["unsure"],
            "n_accept": n_accept, "n_reject": n_reject,
            "n_decided": n_decided, "n_done": n_done,
            "n_pending": n_total - n_done - counts["unsure"],
            "usable_rate": rate, "ci95_low": lo, "ci95_high": hi,
            # 旧字段兼容
            "n_judged": n_decided}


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
#modebar{margin:2px 0 8px;font-size:13px}#modebar select{font:inherit;padding:4px 8px}
#wrap{display:flex;gap:8px;background:#000;border-radius:10px;min-height:320px;align-items:flex-start}
#wrap figure{flex:1;min-width:0;margin:0;text-align:center}
#wrap figcaption{font-size:12px;color:#93a5b3;padding:4px 0 8px}
#wrap .pic{max-width:100%;max-height:calc(100vh - 330px);object-fit:contain;display:block;margin:auto;cursor:default}
#wrap[data-mode="raw"] figure:last-child,#wrap[data-mode="overlay"] figure:first-child{display:none}
@media(max-width:900px){#wrap{flex-direction:column}}
#legend{color:#ef9a3c}#legend b{color:#6fbf73}
#groupbar{margin:2px 0 8px;font-size:13px}
#editbar{display:none;margin:8px 0;padding:10px;background:#12212e;border:1px solid #2d6a9c;border-radius:8px}
#editbar button{font-size:14px;padding:6px 14px;border-radius:6px;border:1px solid #3a4a56;background:#1b242c;color:#dbe6ee;cursor:pointer;margin-right:6px}
#editbar button.warn{background:#8a3a34}#editbar button.go{background:#1e8e4a}
#editStage{position:relative;display:none;background:#000;border-radius:10px;margin-top:8px}
#editStage canvas{display:block;max-width:100%;margin:auto;cursor:crosshair}
#edittip{color:#8fd3ff;font-size:13px;margin:6px 0}
#boxbar{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;align-items:center;min-height:34px}
#boxbar button{font-size:13px;padding:6px 12px;border-radius:8px;border:1px solid #3a4a56;
  background:#1b242c;color:#dbe6ee;cursor:pointer}
#boxbar button.rej{background:#5a2020;color:#ffb4ad;border-color:#8a3a34;text-decoration:line-through}
#btns{display:flex;gap:14px;margin-top:14px}
#btns button{font-size:20px;padding:14px 0;border-radius:12px;border:0;cursor:pointer;flex:1;color:#fff}
#ok{background:#1e8e4a}#no{background:#b3261e}#unsure{background:#8a6d1f}
#sub{display:flex;gap:10px;margin-top:10px;flex-wrap:wrap}
#sub button,#sub a{font-size:14px;padding:8px 14px;border-radius:8px;border:1px solid #3a4a56;background:#1b242c;color:#dbe6ee;cursor:pointer;text-decoration:none}
#msg{color:#ffcf70;font-size:13px;min-height:20px;margin-top:8px}
#done{display:none;background:#161d23;border:1px solid #28333c;border-radius:12px;padding:22px;margin-top:14px}
#done h2{margin:.2em 0}
.small{color:#93a5b3;font-size:13px}
kbd{background:#2a353e;border-radius:4px;padding:1px 6px;font-size:12px}
</style></head><body>
<header>成型标注审查 · <kbd>A</kbd> 可用 / <kbd>D</kbd> 不可用 / <kbd>S</kbd> 不确定 / <kbd>E</kbd> 编辑标注 / <kbd>←</kbd> 上一张 / <kbd>1</kbd><kbd>2</kbd> 取消对应框 ·
编辑内：<kbd>N</kbd>无病灶 <kbd>R</kbd>重标 <kbd>Enter</kbd>保存 <kbd>Esc</kbd>取消 · 真实影像只在本机，不上传
<span id="excludednote" class="small"></span></header>
<div id="bar"><div id="fill"></div></div>
<main>
<div id="meta">加载中…</div>
<div id="groupbar">分组：<select id="groupfilter">
  <option value="all">全部</option>
  <option value="untwin">无孪生</option>
  <option value="twin">有孪生</option>
</select> <span class="small" id="groupinfo"></span></div>
<div id="modebar">显示：<select id="mode">
  <option value="split">并排（原图 / 机器草稿）</option>
  <option value="raw">只看原图</option>
  <option value="overlay">只看叠加</option>
</select> <span class="small" id="legend">橙色=机器候选框 <b>绿色=草稿轮廓</b> · 大图点击不判定</span></div>
<div id="wrap" data-mode="split">
  <figure><img id="picRaw" class="pic" alt="原图（无线）"><figcaption>原图（无线）</figcaption></figure>
  <figure><img id="pic" class="pic" alt="机器草稿"><figcaption>机器草稿（半透明叠加）</figcaption></figure>
</div>
<div id="editbar">
  <b>编辑标注</b>（点顶点拖动微调；新画=连续点击描点，双击/Enter闭合）<br>
  <button id="edraw" class="go">新画多边形</button>
  <button id="eclear">清空轮廓</button>
  <button id="eno" class="warn">无病灶 (N)</button>
  <button id="eredraw" class="warn">清除重标 (R)</button>
  <button id="esave" class="go">保存 (Enter)</button>
  <button id="ecancel">取消 (Esc)</button>
  <span id="edittip"></span>
</div>
<div id="editStage"><canvas id="cvs"></canvas></div>
<div id="boxbar"></div>
<div id="btns">
  <button id="ok">可用 (A)</button>
  <button id="unsure">不确定 (S)</button>
  <button id="no">不可用 (D)</button>
</div>
<div id="sub">
  <button id="prev">上一张 (←)</button>
  <button id="editbtn" style="background:#2d6a9c;color:#fff">编辑标注 (E)</button>
  <button id="undo">撤销 (U)</button>
  <button id="csv">导出 CSV</button>
  <button id="finishbtn" style="display:none;background:#2d6a9c;color:#fff">完成修改</button>
  <span class="small" id="hint"></span>
</div>
<div id="msg"></div>
<div id="done"><h2>全部审完</h2><div id="donebody" class="small"></div>
  <div style="margin-top:14px"><button id="back" style="font-size:16px;padding:10px 18px;border-radius:8px;border:0;background:#2d6a9c;color:#fff;cursor:pointer">返回修改最后几张</button>
  <span class="small">　或按 <kbd>←</kbd> 回上一张改判</span></div>
</div>
</main>
<script>
const token=new URLSearchParams(location.search).get("token");
const $=id=>document.getElementById(id);
let items=[],idx=0,verdicts={},rejected={},history=[],pre=new Image(),preRaw=new Image(),t0=Date.now();
let revisit=false;   // 返工模式：从结束页返回修改，改判后停在当前张不自动跳
let mode=localStorage.getItem("rg_mode")||"split";   // 只看原图 / 并排 / 只看叠加
function imgUrl(i,m){return "/image?token="+encodeURIComponent(token)+"&id="+i+"&mode="+m;}
function applyMode(){
  if(!["raw","split","overlay"].includes(mode))mode="split";
  $("mode").value=mode; $("wrap").dataset.mode=mode; localStorage.setItem("rg_mode",mode);
}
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
function renderBoxes(it){
  const bar=$("boxbar"); bar.replaceChildren();
  const n=it.n_boxes||0;
  if(n<2)return;                       // 单框图不显示取消按钮
  const lab=document.createElement("span"); lab.className="small"; lab.textContent="取消误检框：";
  bar.appendChild(lab);
  const rej=rejected[it.id]||[];
  for(let b=0;b<n;b++){
    const btn=document.createElement("button");
    btn.textContent="框"+(b+1)+" ["+(b+1)+"]"+(rej.includes(b)?"（已取消）":"");
    if(rej.includes(b))btn.classList.add("rej");
    btn.onclick=()=>toggleBox(it,b);
    bar.appendChild(btn);
  }
}
async function toggleBox(it,b){
  const curRej=rejected[it.id]||[];
  const next=curRej.includes(b)?curRej.filter(x=>x!==b):[...curRej,b].sort((x,y)=>x-y);
  rejected[it.id]=next; renderBoxes(it);          // 乐观更新
  // 刷新叠加图（URL 加随机参数绕开缓存）
  $("pic").src=imgUrl(idx,"overlay")+"&t="+Date.now();
  try{
    await api("/api/toggle-box",{id:it.id,index:b});
    $("msg").textContent="";
  }catch(e){
    rejected[it.id]=curRej; renderBoxes(it);
    $("pic").src=imgUrl(idx,"overlay")+"&t="+Date.now();
    $("msg").textContent="取消框失败："+e.message;
  }
}
function show(i){
  idx=i; const it=cur();
  if(!it){ $("pic").removeAttribute("src"); $("picRaw").removeAttribute("src");
    $("hint").textContent=""; $("boxbar").replaceChildren(); $("done").style.display="block"; return; }
  $("done").style.display="none";
  renderBoxes(it);
  $("pic").src=imgUrl(idx,"overlay"); $("picRaw").src=imgUrl(idx,"raw");
  const VL={usable:"可用",unusable:"不可用",unsure:"不确定"};
  $("hint").textContent=it.pid+" · "+short(it.name)+(it.score!=null?" · score="+it.score:"")+
    (verdicts[it.id]?` · 当前判定：${VL[verdicts[it.id]]||verdicts[it.id]}`:"");
  fill();
  const nxt=firstPending(i+1);
  if(nxt>=0){ pre=new Image(); pre.src=imgUrl(nxt,"overlay");
    preRaw=new Image(); preRaw.src=imgUrl(nxt,"raw"); }
}
async function judge(v){
  const it=cur(); if(!it||!["usable","unusable","unsure"].includes(v))return;
  const prev=verdicts[it.id]||null;
  verdicts[it.id]=v; history.push({id:it.id,prev});           // 乐观更新：连按不卡
  const at=idx;
  if(revisit){ show(at); fill(); }        // 返工：停在当前张，方便继续用 ← 挑别的改
  else showNextFrom(at);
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
    $("donebody").innerHTML=`总数 ${s.n_total} · 可用 ${s.n_usable} · 不可用 ${s.n_unusable} · 不确定 ${s.n_unsure} · `+
      `可用率 ${rate}（95% CI ${ci}，只按明确判定算；不确定不计入分母）· 耗时 ${Math.floor(secs/60)}分${secs%60}秒`+
      `<br>已排除 ${s.n_excluded_bright} 张白底图（文字报告截图，未删原图/草稿）`+
      `<br>判定库：${VERDICTS_PATH}`;
  }catch(e){ $("donebody").textContent=e.message; }
}
function csv(){
  api("/api/items").then(d=>{
    const rows=[["pid","name","score","verdict","rejected_boxes","image"]].concat(
      d.items.map(it=>[it.pid,it.name,it.score??"",it.verdict??"",
        (rejected[it.id]||it.rejected_boxes||[]).join(";"),it.image]));
    const text=rows.map(r=>r.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(",")).join("\n");
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob(["\ufeff"+text],{type:"text/csv;charset=utf-8"}));
    a.download="review_verdicts.csv";a.click();URL.revokeObjectURL(a.href);
  }).catch(e=>$("msg").textContent=e.message);
}
let groupFilter=localStorage.getItem("rg_group")||"all";
function applyGroup(){
  groupFilter=$("groupfilter").value;
  localStorage.setItem("rg_group",groupFilter);
  const n=items.filter(it=>groupFilter==="all"||it.group===groupFilter).length;
  $("groupinfo").textContent=`当前组 ${n} 张`;
  // 跳到该组第一张未判图
  const i=firstPending(0);
  if(i>=0)show(i);
}
$("groupfilter").onchange=applyGroup;
function inGroup(it){return groupFilter==="all"||it.group===groupFilter;}
// firstPending 只在组内找
const _origFirstPending=firstPending;
function firstPending(from=0){
  for(let i=from;i<items.length;i++)if(inGroup(items[i])&&!verdicts[items[i].id])return i;
  return -1;
}
async function boot(){
  applyMode();
  const d=await api("/api/items");
  items=d.items; verdicts={}; rejected={};
  items.forEach(it=>{
    if(it.verdict)verdicts[it.id]=it.verdict;
    if(it.rejected_boxes&&it.rejected_boxes.length)rejected[it.id]=it.rejected_boxes;
  });
  if(!items.length){$("meta").textContent="没有候选。";return;}
  $("groupfilter").value=groupFilter;
  const n=items.filter(it=>groupFilter==="all"||it.group===groupFilter).length;
  $("groupinfo").textContent=`当前组 ${n} 张`;
  const i=firstPending(0);
  if(i<0){idx=items.length;fill();$("done").style.display="block";finish();}
  else show(i);
  api("/api/stats").then(s=>{$("excludednote").textContent=
    "已排除 "+s.n_excluded_bright+" 张白底图（文字报告截图，未删原图/草稿）";}).catch(()=>{});
}
function backToReview(){
  // 回到最后一张已判的图改判；改完继续用 ←/A/S/D 逐张修，不受"全部审完"阻挡
  if(!items.length)return;
  revisit=true; $("done").style.display="none"; $("finishbtn").style.display="";
  show(items.length-1);
  $("msg").textContent="返工模式：按 ← 往前翻，A/S/D 改判；改完点结束页按钮可再统计";
}
$("back").onclick=backToReview;
$("finishbtn").onclick=()=>{revisit=false;$("finishbtn").style.display="none";idx=items.length;show(idx);finish();};
$("ok").onclick=()=>judge("usable");
$("unsure").onclick=()=>judge("unsure");
$("no").onclick=()=>judge("unusable");
$("mode").onchange=()=>{mode=$("mode").value;applyMode();};
$("prev").onclick=()=>{
  if(idx>=items.length&&items.length){       // 从结束页回退 → 自动进入返工模式
    revisit=true;$("finishbtn").style.display="";$("done").style.display="none";
    $("msg").textContent="返工模式：A/S/D 改判，← 继续往前翻，改完点「完成修改」";
  }
  if(idx>0){ idx=Math.max(0,idx-1); while(idx>0&&!cur())idx--; show(idx);}
};
$("undo").onclick=undo;
$("csv").onclick=csv;
// ---------------- 画布编辑器 ----------------
let editMode=false, polys=[], curPoly=null, drawMode=false, dragPt=null, natW=0, natH=0, bgImg=null;
function leaveEdit(){ editMode=false; $("editbar").style.display="none"; $("editStage").style.display="none";
  $("wrap").style.display="flex"; polys=[]; curPoly=null; drawMode=false; }
async function enterEdit(){
  const it=cur(); if(!it)return;
  editMode=true; drawMode=false; curPoly=null;
  $("editbar").style.display="block"; $("wrap").style.display="none";
  $("editStage").style.display="block";
  const d=await api("/api/shapes?id="+idx);
  natW=d.width; natH=d.height;
  polys=d.shapes.map(s=>({label:s.label||"mass",points:s.points.map(p=>[p[0],p[1]])}));
  bgImg=new Image(); bgImg.src=imgUrl(idx,"raw");
  bgImg.onload=()=>{ resizeCanvas(); draw(); };
  $("edittip").textContent=`原图 ${natW}×${natH} · ${polys.length} 个轮廓`;
}
function resizeCanvas(){
  const c=$("cvs");
  const maxw=$("editStage").clientWidth||800;
  const scale=Math.min(1, maxw/natW, (window.innerHeight-360)/natH);
  c.width=Math.round(natW*scale); c.height=Math.round(natH*scale);
  c._scale=scale;
}
function toNat(x,y){const c=$("cvs"),r=c.getBoundingClientRect();
  return [(x-r.left)/c._scale,(y-r.top)/c._scale];}
function draw(){
  const c=$("cvs"),g=c.getContext("2d");
  g.clearRect(0,0,c.width,c.height);
  if(bgImg&&bgImg.complete)g.drawImage(bgImg,0,0,c.width,c.height);
  const sc=c._scale;
  polys.forEach((p,i)=>{
    if(p.points.length<2)return;
    g.beginPath();
    p.points.forEach((pt,j)=>{const x=pt[0]*sc,y=pt[1]*sc; j?g.lineTo(x,y):g.moveTo(x,y);});
    g.closePath(); g.strokeStyle="#7CFC00"; g.lineWidth=2; g.stroke();
    g.fillStyle="rgba(124,252,0,0.12)"; g.fill();
    p.points.forEach(pt=>{g.beginPath();g.arc(pt[0]*sc,pt[1]*sc,4,0,7);g.fillStyle="#fff";g.fill();g.strokeStyle="#0a0";g.stroke();});
  });
  if(curPoly&&curPoly.points.length){
    g.beginPath();
    curPoly.points.forEach((pt,j)=>{const x=pt[0]*sc,y=pt[1]*sc; j?g.lineTo(x,y):g.moveTo(x,y);});
    g.strokeStyle="#ff8c00"; g.lineWidth=2; g.stroke();
    curPoly.points.forEach(pt=>{g.beginPath();g.arc(pt[0]*sc,pt[1]*sc,4,0,7);g.fillStyle="#ff8c00";g.fill();});
  }
}
function hitVertex(x,y){
  const c=$("cvs"),sc=c._scale,r=c.getBoundingClientRect();
  const nx=(x-r.left)/sc,ny=(y-r.top)/sc;
  for(let i=0;i<polys.length;i++)for(let j=0;j<polys[i].points.length;j++){
    const pt=polys[i].points[j];
    if(Math.hypot(pt[0]-nx,pt[1]-ny)<8/sc)return{poly:i,pt:j};
  }
  return null;
}
$("cvs").addEventListener("mousedown",e=>{
  if(!editMode)return;
  if(drawMode){ // 新画描点
    const[x,y]=toNat(e.clientX,e.clientY);
    if(!curPoly)curPoly={label:"mass",points:[]};
    curPoly.points.push([x,y]); draw();
  }else{
    const hit=hitVertex(e.clientX,e.clientY);
    if(hit)dragPt=hit;
  }
});
$("cvs").addEventListener("mousemove",e=>{
  if(dragPt){const[x,y]=toNat(e.clientX,e.clientY);
    polys[dragPt.poly].points[dragPt.pt]=[x,y];draw();}
});
window.addEventListener("mouseup",()=>{dragPt=null;});
$("cvs").addEventListener("dblclick",e=>{if(drawMode)finishPoly();});
function finishPoly(){
  if(curPoly&&curPoly.points.length>=3){polys.push(curPoly);}
  curPoly=null; drawMode=false; draw();
  $("edittip").textContent=`已 ${polys.length} 个轮廓 · 可继续新画或拖点微调`;
}
$("edraw").onclick=()=>{drawMode=true;curPoly=null;$("edittip").textContent="点击描点，双击/Enter闭合";};
$("eclear").onclick=()=>{polys=[];curPoly=null;draw();$("edittip").textContent="已清空（未保存）";};
$("ecancel").onclick=()=>{leaveEdit();show(idx);};
$("esave").onclick=()=>saveEdit();
$("eno").onclick=()=>{polys=[];curPoly=null;saveEdit("no_lesion");};
$("eredraw").onclick=()=>{polys=[];curPoly=null;drawMode=true;draw();$("edittip").textContent="已清除，请重新描点";};
async function saveEdit(forceVerdict){
  const it=cur(); if(!it)return;
  const shapes=polys.filter(p=>p.points.length>=3).map(p=>({label:p.label,points:p.points}));
  const verdict=forceVerdict||(shapes.length?"edited":"no_lesion");
  try{
    await api("/api/save",{id:it.id,shapes,verdict});
    verdicts[it.id]=verdict;
    $("msg").textContent=`已保存（${verdict}）`;
    leaveEdit(); showNextFrom(idx);
  }catch(e){$("msg").textContent="保存失败："+e.message;}
}
$("editbtn").onclick=enterEdit;
document.addEventListener("keydown",e=>{
  if(e.target&&/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return;
  const k=e.key;
  if(editMode){
    if(k==="Enter"){e.preventDefault(); if(drawMode)finishPoly(); else saveEdit();}
    else if(k==="Escape"){e.preventDefault();leaveEdit();show(idx);}
    else if(k==="n"||k==="N"){e.preventDefault();$("eno").onclick();}
    else if(k==="r"||k==="R"){e.preventDefault();$("eredraw").onclick();}
    else if(k==="Delete"||k==="Backspace"){ // 删除最后一个多边形
      if(polys.length){polys.pop();draw();}
    }
    return;
  }
  if(k==="e"||k==="E"){e.preventDefault();enterEdit();return;}
  if(k==="a"||k==="A"){e.preventDefault();judge("usable");}
  else if(k==="s"||k==="S"){e.preventDefault();judge("unsure");}
  else if(k==="d"||k==="D"){e.preventDefault();judge("unusable");}
  else if(k==="1"||k==="2"){                 // 数字键 = 取消/恢复对应编号的框
    const it=cur();
    if(it && (it.n_boxes||0)>(k==="1"?0:1)){e.preventDefault();toggleBox(it,Number(k)-1);}
  }
  else if(k==="ArrowLeft"){e.preventDefault();$("prev").onclick();}
  else if(k==="u"||k==="U"){e.preventDefault();undo();}
});
$("msg").textContent="";
boot().catch(e=>{$("msg").textContent="加载失败："+e.message});
</script></body></html>'''


# ---------------------------------------------------------------------------
# HTTP 服务
# ---------------------------------------------------------------------------

def make_server(report_root, verdicts_path, cache_root, port: int = 8768, sandbox_root=None):
    token = secrets.token_urlsafe(24)
    verdicts_path = Path(verdicts_path).resolve()
    cache_root = Path(cache_root).resolve()
    sandbox_root = Path(sandbox_root or DEFAULT_SANDBOX).resolve()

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
                    mode = q.get("mode", ["overlay"])[0]
                    if mode not in ("raw", "overlay"):
                        raise ValueError("mode 只能是 raw 或 overlay")
                    items = collect_items(report_root)
                    if not 0 <= i < len(items):
                        raise ValueError("图片索引越界（只允许 /api/items 里的图）")
                    it = items[i]
                    if mode == "raw":
                        path = ensure_raw(it, cache_root)
                    else:
                        it["shapes"] = item_shapes(it)
                        it["rejected"] = rejected_of(load_verdicts(verdicts_path), it["id"])
                        path = ensure_overlay(it, cache_root)
                    self.send_body(200, Path(path).read_bytes(), "image/jpeg")
                elif u.path == "/api/shapes":
                    i = int(q.get("id", ["-1"])[0])
                    items = collect_items(report_root)
                    if not 0 <= i < len(items):
                        raise ValueError("索引越界")
                    it = items[i]
                    verdicts = load_verdicts(verdicts_path)
                    sj = sandbox_json_path(it, sandbox_root)
                    if sj.exists():                       # 人工编辑版优先
                        doc = _read_json(sj, {})
                        shapes = doc.get("shapes", [])
                        im = cv2.imread(str(it["image"]))
                        h, w = (im.shape[0], im.shape[1]) if im is not None else (0, 0)
                    else:
                        im = cv2.imread(str(it["image"]))
                        h, w = (im.shape[0], im.shape[1]) if im is not None else (800, 1000)
                        raw = _shapes_of(it.get("json_path"))
                        shapes, _ = review_shapes.process_shapes(
                            raw, rejected_of(verdicts, it["id"]), (h, w))
                    self.json(200, {"id": it["id"], "shapes": shapes,
                                    "width": w, "height": h, "edited": sj.exists()})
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
                if u.path == "/api/toggle-box":
                    cid = payload.get("id")
                    idx = payload.get("index")
                    if not isinstance(idx, int) or isinstance(idx, bool):
                        raise ValueError("index 必须是整数候选序号")
                    ent = next((x for x in items if x["id"] == cid), None)
                    if ent is None:
                        raise ValueError("id 不在本批候选中")
                    if not 0 <= idx < len(ent.get("candidates", [])):
                        raise ValueError("候选序号越界")
                    rejected = toggle_rejected(verdicts, cid, idx)
                    _write_json_atomic(verdicts_path, verdicts)
                    self.json(200, {"id": cid, "index": idx, "rejected_boxes": rejected})
                elif u.path == "/api/verdict":
                    cid = payload.get("id")
                    v = payload.get("verdict")
                    if v not in VERDICTS:
                        raise ValueError("verdict 只允许 usable/unusable")
                    if cid not in ids:
                        raise ValueError("id 不在本批候选中（只接受 /api/items 里的 id）")
                    rec = verdicts.get(cid) if isinstance(verdicts.get(cid), dict) else {}
                    rec.update({"verdict": v,
                                "at": datetime.now().isoformat(timespec="seconds"),
                                "reviewer": payload.get("reviewer") or "本机"})
                    verdicts[cid] = rec   # 保留先前的 rejected_boxes
                    _write_json_atomic(verdicts_path, verdicts)
                    s = compute_stats(items, verdicts)
                    self.json(200, {"n_usable": s["n_usable"], "n_unusable": s["n_unusable"],
                                    "n_total": s["n_total"], "rate": s["usable_rate"]})
                elif u.path == "/api/save":
                    cid = payload.get("id")
                    ent = next((x for x in items if x["id"] == cid), None)
                    if ent is None:
                        raise ValueError("id 不在本批候选中")
                    shapes = payload.get("shapes")
                    if not isinstance(shapes, list):
                        raise ValueError("shapes 必须是数组")
                    verdict = payload.get("verdict") or ("edited" if shapes else "no_lesion")
                    if verdict not in VERDICTS:
                        raise ValueError("非法 verdict")
                    # 校验顶点为数字
                    clean = []
                    for s in shapes:
                        pts = [[float(a), float(b)] for a, b in (s.get("points") or [])]
                        if len(pts) >= 3:
                            clean.append({"label": s.get("label", "mass"), "points": pts,
                                          "shape_type": "polygon", "group_id": None, "flags": {}})
                    save_sandbox(ent, clean, sandbox_root)
                    rec = verdicts.get(cid) if isinstance(verdicts.get(cid), dict) else {}
                    rec.update({"verdict": verdict, "edited": bool(clean),
                                "at": datetime.now().isoformat(timespec="seconds"),
                                "reviewer": "review_editor", "n_shapes": len(clean)})
                    verdicts[cid] = rec
                    _write_json_atomic(verdicts_path, verdicts)
                    self.json(200, {"id": cid, "n_shapes": len(clean), "verdict": verdict})
                elif u.path == "/api/export":
                    out = payload.get("out") or (Path(report_root).parent / "reviewed_export")
                    log = export_reviewed(report_root, verdicts_path, sandbox_root, out)
                    self.json(200, log)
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
    parser.add_argument("--sandbox", type=Path, default=DEFAULT_SANDBOX,
                        help="人工标注沙箱（不写患者目录）")
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    count = {}
    items = collect_items(args.report_root, count_out=count)
    print(f"共 {len(items)} 张待审（按图去重）；已排除白底图 {count['n_excluded_bright']} 张"
          "（文字报告截图，未删原图/草稿）；判定库：" + str(args.verdicts), flush=True)
    server, url = make_server(args.report_root, args.verdicts, args.cache_root, args.port,
                              sandbox_root=args.sandbox)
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
