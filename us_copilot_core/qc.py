"""规则质控：人改完、回收之前，机械地查一遍"规范违例"和"疑似不该标的帧"。

只做**可机械判定**的检查，不做临床判断，也不改任何文件：
- error（会让 JSON 不可用 / 违反词表）：JSON 读不了、结构/坐标非法、label 不在词表；
- warning（需要人看一眼）：没有任何 shape、病灶过小/过大、两个 shape 重叠（规范要求相连病灶人工切开）、
  两个 shape 几乎重合（疑似重复）、标注落在疑似彩色多普勒帧上。

"彩色帧"启发式没有真值验证：在 P001/P004~P007 共 166 帧上彩色像素占比最高仅 3.4%，没有可分的双峰，
所以只按占比排序并以保守阈值提示"候选"，**绝不自动剔除或自动删标注**，由人确认。
"""
import json
from pathlib import Path

import cv2
import numpy as np

from . import labelme_io
from .review_image_io import imread as review_imread, imwrite as review_imwrite

# --- 阈值（经验值；彩色帧阈值未经真值验证）---
COLOR_CHROMA = 40          # 像素三通道最大差 > 此值算"有颜色"（灰阶图 JPEG 噪声一般 <10）
COLOR_FRAC_FLAG = 0.01     # 中央区域有颜色的像素占比 > 此值 → 疑似彩色多普勒帧（候选，需人确认）
COLOR_CENTER = (0.1, 0.9)  # 只看中央区域，避开边缘的界面彩色图标/文字
TINY_AREA_FRAC = 0.0005    # 面积 < 图像面积的 0.05%（1024x768 约 390 px²）→ 过小
HUGE_AREA_FRAC = 0.5       # 面积 > 图像面积的一半 → 疑似画错
OVERLAP_FRAC = 0.2         # 交集 / 较小面积 ≥ 此值 → 两个 shape 重叠（相连病灶应人工切开）
DUPLICATE_FRAC = 0.9       # 交集 / 较小面积 ≥ 此值 → 几乎重合，疑似重复


def color_fraction(img_bgr: np.ndarray) -> float:
    """中央区域"有颜色"像素的占比（0~1）。灰度图直接返回 0。"""
    if img_bgr.ndim == 2:
        return 0.0
    b, g, r = (img_bgr[..., i].astype(np.int16) for i in range(3))
    chroma = np.maximum(np.maximum(abs(r - g), abs(g - b)), abs(r - b))
    h, w = chroma.shape
    c = chroma[int(h * COLOR_CENTER[0]):int(h * COLOR_CENTER[1]),
               int(w * COLOR_CENTER[0]):int(w * COLOR_CENTER[1])]
    return float((c > COLOR_CHROMA).mean()) if c.size else 0.0


def _issue(level: str, image: str, code: str, msg: str) -> dict:
    return {"level": level, "image": image, "code": code, "msg": msg}


def check_doc(doc: dict, image: str, color_frac: float | None = None) -> list[dict]:
    """检查单个 labelme 文档，返回 issue 列表（可能为空）。"""
    if not isinstance(doc, dict):
        return [_issue("error", image, "invalid", "文档不是 JSON 对象")]
    issues: list[dict] = []
    shapes = doc.get("shapes")
    if isinstance(shapes, list) and not shapes:
        # validate_labelme 把空 shapes 当错误；对质控来说这是"没标"，是提醒不是损坏
        issues.append(_issue("warning", image, "no_shapes", "没有任何 shape（该帧还没标，或人删光了）"))
        errs = [e for e in labelme_io.validate_labelme(doc) if e != "shapes 为空"]
    else:
        errs = labelme_io.validate_labelme(doc)
    for e in errs:
        issues.append(_issue("error", image, "invalid", e))
    if errs:
        return issues          # 结构坏了就别再算几何，避免二次报错
    w, h = doc["imageWidth"], doc["imageHeight"]

    bad = labelme_io.check_labels([s.get("label") for s in shapes])
    for b in bad:
        issues.append(_issue("error", image, "bad_label", b))

    polys, areas = [], []
    for i, s in enumerate(shapes):
        poly = labelme_io.shape_polygon(s)
        if poly is None:
            issues.append(_issue("warning", image, "non_area_shape",
                                 f"shape[{i}] 不是面状（线/点），不参与分割与回收"))
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
        a = int(m.sum())
        polys.append((i, m))
        areas.append(a)
        if a < TINY_AREA_FRAC * w * h:
            issues.append(_issue("warning", image, "tiny_shape", f"shape[{i}] 面积仅 {a}px²，过小"))
        elif a > HUGE_AREA_FRAC * w * h:
            issues.append(_issue("warning", image, "huge_shape", f"shape[{i}] 占图像 {a / (w * h):.0%}，疑似画错"))
    for x in range(len(polys)):
        for y in range(x + 1, len(polys)):
            (i, mi), (j, mj) = polys[x], polys[y]
            small = min(areas[x], areas[y])
            if small == 0:
                continue
            frac = int((mi & mj).sum()) / small
            if frac >= DUPLICATE_FRAC:
                issues.append(_issue("warning", image, "duplicate_shape",
                                     f"shape[{i}] 与 shape[{j}] 几乎重合（{frac:.0%}），疑似重复"))
            elif frac >= OVERLAP_FRAC:
                issues.append(_issue("warning", image, "overlapping_shapes",
                                     f"shape[{i}] 与 shape[{j}] 重叠 {frac:.0%}：相连病灶应人工切开成两个互不重叠的多边形"))
    if color_frac is not None and color_frac > COLOR_FRAC_FLAG:
        issues.append(_issue("warning", image, "color_frame_annotated",
                             f"该帧彩色像素占 {color_frac:.1%}，疑似彩色多普勒帧（规范：彩色图不标）。"
                             "启发式未经真值验证，请人确认"))
    return issues


def _json_files(patient_dir: Path) -> list[Path]:
    """患者目录下的标注 JSON（含 ref/），跳过 _ai_original/_predictions 等下划线目录。"""
    out = []
    for p in sorted(patient_dir.rglob("*.json")):
        rel = p.relative_to(patient_dir)
        if any(part.startswith("_") for part in rel.parts[:-1]) or p.name.startswith("_"):
            continue
        out.append(p)
    return out


MAX_ISSUES = 50   # 返回的 issue 条数上限（适配器不该被同类问题刷屏）；by_code 与计数仍是全量


def qc_patient(patient_dir: str | Path, max_issues: int = MAX_ISSUES) -> dict:
    """整个患者目录的质控报告。不修改任何文件。

    issues 先放 error 再放 warning，超过 max_issues 截断（truncated=True），
    n_errors / n_warnings / by_code 始终是全量统计。
    """
    d = Path(patient_dir).resolve()
    jsons = _json_files(d)
    images = sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
    if (d / "ref").exists():
        images += sorted((d / "ref").glob("*.jpg")) + sorted((d / "ref").glob("*.png"))

    color: dict[str, float] = {}
    for p in images:
        img = review_imread(str(p))
        if img is not None:
            color[str(p.relative_to(d))] = round(color_fraction(img), 4)

    issues: list[dict] = []
    annotated: set[str] = set()
    for jp in jsons:
        rel = str(jp.relative_to(d))
        try:
            doc = json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            issues.append(_issue("error", rel, "invalid", f"JSON 读取/解析失败: {e}"))
            continue
        key = str(jp.with_suffix(".jpg").relative_to(d))
        if key not in color:
            key = str(jp.with_suffix(".png").relative_to(d))
        if doc.get("shapes"):
            annotated.add(key)
        issues += check_doc(doc, rel, color.get(key))

    candidates = sorted(({"image": k, "color_frac": v, "annotated": k in annotated}
                         for k, v in color.items() if v > COLOR_FRAC_FLAG),
                        key=lambda r: -r["color_frac"])
    n_err = sum(i["level"] == "error" for i in issues)
    by_code: dict[str, int] = {}
    for i in issues:
        by_code[i["code"]] = by_code.get(i["code"], 0) + 1
    issues.sort(key=lambda i: i["level"] != "error")      # 稳定排序：error 在前，其余保持原序
    return {"pid": d.name, "n_json": len(jsons), "n_images": len(images),
            "n_errors": n_err, "n_warnings": len(issues) - n_err, "ok": n_err == 0,
            "by_code": by_code, "issues": issues[:max_issues],
            "truncated": len(issues) > max_issues, "color_candidates": candidates[:20]}
