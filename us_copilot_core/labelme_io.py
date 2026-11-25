"""mask / polygon 与 labelme JSON 的互转、校验、存盘（含 AI 原始版备份）。"""
import json
import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

AI_BASELINE_DIR = "_ai_original"
# 师兄 2026-10-27 定案的 label 分类：低回声肿物/主肿物→mass，囊性结节→cystic，混合肿物→mixed。
# 与组内既有标注词表是否一致尚未确认（AGENTS.md §3），冲突时改这里一处即可。
LABELS = ("mass", "cystic", "mixed")
# 机器轮廓出口抽稀（P6）：MedSAM2 原始轮廓 60–80 点没法手改，等弧长重采样到约 20 点。
# 主 JSON 与 _ai_original 由 save_annotation 用同一份顶点写盘，天然同步，
# recycle 不会把抽稀记成人工修正。
SIMPLIFY_MAX_POINTS = 20


def simplify_polygon(points, max_points: int = SIMPLIFY_MAX_POINTS) -> list[list[float]]:
    """闭合多边形等弧长重采样到至多 max_points 个顶点（默认约 20）。

    只用于机器轮廓出口（preannotate/segment_unprompted 等经 preannotate 的路径）。
    采样点落在原轮廓边上（不是视觉拟合），顶点数 ≤ max_points 时不改动。
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points 必须是 N×2 顶点")
    if len(pts) <= max_points:
        return [[float(x), float(y)] for x, y in pts]
    closed = np.vstack([pts, pts[:1]])
    seg = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    total = float(seg.sum())
    if total <= 0:
        return [[float(x), float(y)] for x, y in pts[:max_points]]
    targets = np.linspace(0.0, total, max_points, endpoint=False)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    for t in targets:
        i = min(int(np.searchsorted(cum, t, side="right") - 1), len(pts) - 1)
        frac = (t - cum[i]) / seg[i] if seg[i] > 0 else 0.0
        p = closed[i] + frac * (closed[i + 1] - closed[i])
        out.append([float(p[0]), float(p[1])])
    return out


def check_labels(labels, allowed=LABELS) -> list[str]:
    """逐个检查 label 是否在词表内，返回错误列表。"""
    return [f"label[{i}]={l!r} 不在词表 {list(allowed)} 内"
            for i, l in enumerate(labels) if l not in allowed]


def mask_to_polygon(mask: np.ndarray) -> tuple[list[list[int]] | None, int]:
    """单个病灶的掩膜 → 一个多边形（取面积最大的外轮廓）。

    一个 box = 一个病灶 = 一个 polygon；掩膜里零散的小碎块不单独成 shape，
    返回 (points 或 None, 被丢弃的碎块数)。
    """
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_TC89_KCOS)
    contours = [c for c in contours if len(c) >= 3]
    if not contours:
        return None, 0
    main = max(contours, key=cv2.contourArea)
    return main.reshape(-1, 2).tolist(), len(contours) - 1


def mask_to_labelme(mask: np.ndarray, image_path: str | Path, label: str = "lesion") -> dict:
    """掩膜 → labelme 文档 dict（不写盘）。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)
    h, w = mask.shape[:2]
    shapes = [{"label": label, "points": c.reshape(-1, 2).tolist(),
               "shape_type": "polygon", "group_id": None, "flags": {}}
              for c in contours if len(c) >= 3]
    return {"version": "5.0.1", "flags": {}, "shapes": shapes,
            "imagePath": Path(image_path).name, "imageData": None,
            "imageHeight": int(h), "imageWidth": int(w)}


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_labelme(doc) -> list[str]:
    """校验 labelme 文档，返回错误列表（空 = 合法）。

    坐标按像素下标严格判断：0 <= x < imageWidth、0 <= y < imageHeight。
    与 skill/us-annotate/scripts/selfcheck.py 规则保持一致（Skill 需独立安装，不能 import core）。
    """
    if not isinstance(doc, dict):
        return ["文档不是 JSON 对象"]
    errs: list[str] = []
    for k in ("version", "shapes", "imagePath", "imageHeight", "imageWidth"):
        if k not in doc:
            errs.append(f"缺字段 {k}")
    w, h = doc.get("imageWidth"), doc.get("imageHeight")
    size_ok = True
    for name, v in (("imageWidth", w), ("imageHeight", h)):
        if name in doc and not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            errs.append(f"{name} 必须是正整数: {v!r}")
            size_ok = False
    if "imageWidth" not in doc or "imageHeight" not in doc:
        size_ok = False
    shapes = doc.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        errs.append("shapes 为空")
        shapes = []
    for i, s in enumerate(shapes):
        if not isinstance(s, dict):
            errs.append(f"shape[{i}] 不是对象")
            continue
        label = s.get("label")
        if not isinstance(label, str) or not label.strip():
            errs.append(f"shape[{i}] label 为空")
        pts = s.get("points")
        if not isinstance(pts, list) or len(pts) < 3:
            errs.append(f"shape[{i}] 点数<3")
            pts = pts if isinstance(pts, list) else []
        for pt in pts:
            if not (isinstance(pt, (list, tuple)) and len(pt) == 2
                    and _is_num(pt[0]) and _is_num(pt[1])):
                errs.append(f"shape[{i}] 非法坐标点 {pt!r}")
                continue
            x, y = pt
            if size_ok and not (0 <= x < w and 0 <= y < h):
                errs.append(f"shape[{i}] 坐标越界 ({x},{y})，图像 {w}x{h}")
    ip = doc.get("imagePath", "")
    if not isinstance(ip, str) or not ip:
        errs.append(f"imagePath 非法: {ip!r}")
    elif "/" in ip or "\\" in ip:
        errs.append(f"imagePath 应为纯文件名: {ip}")
    return errs


def atomic_write_text(path: str | Path, text: str) -> None:
    """同目录临时文件 + os.replace：写到一半崩溃也不会留下半截 JSON。"""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_annotation(patient_dir: str | Path, image_path: str | Path,
                    polygons: list[list[list[float]]], label: str = "lesion",
                    overwrite: bool = False, ai_baseline: bool = False,
                    labels: list[str] | None = None,
                    allowed_labels: tuple[str, ...] | None = None) -> str:
    """把多边形存成 labelme JSON（与图像同名同目录），返回绝对路径。

    labels 与 polygons 一一对应（一帧多病灶、各自 label）；不给则全部用 label。
    allowed_labels 不为 None 时，label 必须在词表内，否则 ValueError。
    写盘前过 validate_labelme，不合法直接 ValueError，不落盘。
    ai_baseline=True 时（AI 预标注路径），同步把这份 AI 输出写到同级 _ai_original/，
    作为后续 recycle diff 的"改前"基线。人用 labelme 保存会覆盖主 JSON，
    备份不动——这正是修正信号的来源。覆盖写入 AI 结果时基线随之刷新，
    所以覆盖前应先 recycle，否则未回收的人工修正会丢失。
    """
    img_path = Path(image_path).resolve()
    out = img_path.with_suffix(".json")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} 已存在；确认覆盖请传 overwrite=True")
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"读不到图像: {img_path}")
    h, w = img.shape[:2]
    if labels is None:
        labels = [label] * len(polygons)
    if len(labels) != len(polygons):
        raise ValueError(f"labels 个数({len(labels)})必须与 polygons 个数({len(polygons)})一致")
    if allowed_labels is not None:
        bad = check_labels(labels, allowed_labels)
        if bad:
            raise ValueError("；".join(bad))
    doc = {
        "version": "5.0.1", "flags": {},
        "shapes": [{"label": lb, "points": p,
                    "shape_type": "polygon", "group_id": None, "flags": {}}
                   for lb, p in zip(labels, polygons)],
        "imagePath": img_path.name, "imageData": None,
        "imageHeight": int(h), "imageWidth": int(w),
    }
    errs = validate_labelme(doc)
    if errs:
        raise ValueError("labelme 校验未通过，未写盘：" + "；".join(errs))
    for s in doc["shapes"]:
        s["points"] = [[float(x), float(y)] for x, y in s["points"]]
    text = json.dumps(doc, ensure_ascii=False, indent=2)
    atomic_write_text(out, text)
    if ai_baseline:
        bak_dir = img_path.parent / AI_BASELINE_DIR
        if not bak_dir.exists():
            bak_dir.mkdir()
        atomic_write_text(bak_dir / out.name, text)
    return str(out)


def shape_polygon(shape: dict) -> list[list[float]] | None:
    """labelme shape → 闭合多边形顶点；不是面状 shape（点/线）返回 None。

    人在 labelme 里可能用矩形（2 点）或圆（圆心+圆周点），统一转成多边形，
    否则 fillPoly 会把 2 个点画成一条线，修正量记账就错了。
    """
    pts = shape.get("points") or []
    st = shape.get("shape_type") or "polygon"
    if st == "polygon":
        return [list(p) for p in pts] if len(pts) >= 3 else None
    if st == "rectangle" and len(pts) == 2:
        (xa, ya), (xb, yb) = pts
        x1, x2, y1, y2 = min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    if st == "circle" and len(pts) == 2:
        (cx, cy), (px, py) = pts
        r = math.hypot(px - cx, py - cy)
        return [[cx + r * math.cos(t), cy + r * math.sin(t)]
                for t in np.linspace(0, 2 * math.pi, 64, endpoint=False)]
    return None


def poly_mask(json_path: str | Path) -> np.ndarray:
    """labelme JSON → 二值掩膜（面状 shape 全部填充）。"""
    j = json.loads(Path(json_path).read_text(encoding="utf-8"))
    m = np.zeros((j["imageHeight"], j["imageWidth"]), np.uint8)
    for s in j.get("shapes", []):
        poly = shape_polygon(s)
        if poly is not None:
            cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
    return m
