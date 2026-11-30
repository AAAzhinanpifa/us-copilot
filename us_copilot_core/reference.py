"""本地参照前处理：PDF 候选 → 自动筛选 / 人工复核 → ROI → 四点组。

不覆盖原图/已有 ref 标注；前处理配置不是独立人工真值。
自动路径状态：machine_auto / needs_review / not_selected；与人工确认字段分开记录，
不得把 roi_confirmed/boxes_confirmed/selected 改写成机器通过。
"""
import hashlib
import json
import math
import time
from numbers import Integral, Real
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from . import caliper
from .labelme_io import atomic_write_text
from .review_image_io import imread as review_imread, imwrite as review_imwrite

REVIEW_FILE = "_ref_review.json"
CANDIDATE_DIR = "_ref_candidates"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
AUTO_POLICY_VERSION = "auto-screen-v1"
# ROI 可信度：未校准经验规则（纹理建议区域相对整图的占比与边距）。
ROI_AREA_MIN, ROI_AREA_MAX = 0.18, 0.92
ROI_TOP_MAX = 0.22          # 建议 ROI 顶边不应贴在信息栏（相对图高）
ROI_SIDE_MAX = 0.08         # 左右黑边被裁掉后，ROI 左右边距通常 > 此值（相对图宽）
ROI_MIN_SIDE_PX = 120


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_image(patient_dir, image) -> Path:
    d = Path(patient_dir).resolve()
    p = Path(image)
    p = (p if p.is_absolute() else d / p).resolve()
    if not p.is_relative_to(d) or p.suffix.lower() not in IMAGE_EXTS:
        raise ValueError("只能使用本患者目录内的图像")
    if not p.is_file():
        raise FileNotFoundError(f"找不到图像: {p.name}")
    return p


def _load_image(patient_dir, image):
    p = resolve_image(patient_dir, image)
    img = review_imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像: {p.name}")
    return p, img


def validate_roi(roi, width, height) -> list[int]:
    if (not isinstance(roi, (list, tuple)) or len(roi) != 4
            or any(not isinstance(v, Real) or isinstance(v, bool) or not math.isfinite(v) for v in roi)):
        raise ValueError("ROI 必须是原图 [x1,y1,x2,y2] 四个有限数值")
    x1, y1, x2, y2 = roi
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("ROI 必须在原图内且面积大于零")
    out = [int(math.ceil(v)) for v in roi]
    if out[0] >= out[2] or out[1] >= out[3]:
        raise ValueError("ROI 内没有有效像素")
    return out


def suggest_roi(image: np.ndarray) -> dict:
    """纹理大连通区的边界建议；不是医学内容识别，不会自动确认。

    粗尺度纹理/亮度 + 形态学闭合，避免把病灶内部暗区当成裁剪孔。
    失败时返回空 ROI，请人手动框；固定中央百分比不作为真值。
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, 320 / max(h, w))
    small = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))))
    src = small.astype(np.float32)
    mean = cv2.blur(src, (11, 11))
    std = np.sqrt(np.maximum(0, cv2.blur(src * src, (11, 11)) - mean * mean))
    mask = ((mean > 14) & (std > 5)).astype(np.uint8)
    sh, sw = mask.shape
    # 先验：顶部信息栏与左右黑边通常不是超声有效区（未校准启发式）。
    mask[:max(1, int(0.08 * sh)), :] = 0
    left_w, right_w = max(1, int(0.05 * sw)), max(1, int(0.05 * sw))
    if float(small[:, :left_w].mean()) < 18:
        mask[:, :left_w] = 0
    if float(small[:, sw - right_w:].mean()) < 18:
        mask[:, sw - right_w:] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, sw // 25), max(3, sh // 25)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    choices = []
    for x, y, bw, bh, area in stats[1:n]:
        if area < 0.08 * sw * sh or bw < 0.2 * sw or bh < 0.2 * sh:
            continue
        central = 1 - min(0.8, abs((x + bw / 2) / sw - 0.5))
        choices.append((area * central, x, y, bw, bh))
    roi = None
    if choices:
        _, x, y, bw, bh = max(choices)
        pad = max(2, round(0.01 * max(sw, sh)))
        roi = [max(0, math.floor((x - pad) * w / sw)),
               max(0, math.floor((y - pad) * h / sh)),
               min(w, math.ceil((x + bw + pad) * w / sw)),
               min(h, math.ceil((y + bh + pad) * h / sh))]
        # 再按列/行亮度收紧，尽量裁掉侧边黑界面与顶部信息栏（不保证医学正确）。
        roi = _tighten_roi(gray, roi)
    return {"roi": roi, "roi_confirmed": False, "method": "texture-component-v1",
            "note": "仅为超声区域建议；请排除信息栏和侧边界面，并检查没有裁掉真实十字。"}


def _tighten_roi(gray: np.ndarray, roi: list[int]) -> list[int]:
    x1, y1, x2, y2 = roi
    crop = gray[y1:y2, x1:x2].astype(np.float32)
    if crop.size == 0:
        return roi
    ch, cw = crop.shape
    col_mean = crop.mean(axis=0)
    col_std = crop.std(axis=0)
    row_mean = crop.mean(axis=1)
    row_std = crop.std(axis=1)
    active_c = (col_mean > 18) & (col_std > 4)
    active_r = (row_mean > 18) & (row_std > 4)
    if not active_c.any() or not active_r.any():
        return roi
    left, right = int(np.argmax(active_c)), int(cw - 1 - np.argmax(active_c[::-1]))
    top, bottom = int(np.argmax(active_r)), int(ch - 1 - np.argmax(active_r[::-1]))
    if right - left < 0.2 * cw or bottom - top < 0.2 * ch:
        return roi
    return [x1 + left, y1 + top, x1 + right + 1, y1 + bottom + 1]


def prepare_candidates(patient_dir) -> dict:
    """导出所有 PDF 嵌入图供人选，不按宽高比淘汰；原 bytes 尽量保持。

    保存到独立 _ref_candidates/，内容寻址文件名，不覆盖现有 ref/ 或文件。
    PDF 页面组合图不一定是单个嵌入图，遇到此类版式仍需人工检查原 PDF。
    """
    d = Path(patient_dir).resolve()
    if not d.is_dir():
        raise FileNotFoundError("患者目录不存在")
    pdfs = sorted(d.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"{d.name} 没有 PDF 报告")
    out_dir = d / CANDIDATE_DIR
    if out_dir.exists() and (out_dir.is_symlink() or not out_dir.is_dir()):
        raise ValueError("候选目录不可用")
    if not out_dir.exists():
        out_dir.mkdir()
    saved, seen = [], set()
    for pdf in pdfs:
        tag = _digest(pdf)[:12]
        with pymupdf.open(pdf) as doc:
            for page in doc:
                for info in page.get_images(full=True):
                    xref = info[0]
                    if (tag, xref) in seen:
                        continue
                    seen.add((tag, xref))
                    data = doc.extract_image(xref)
                    ext = "jpg" if data["ext"] in ("jpg", "jpeg") else data["ext"]
                    content = data["image"]
                    if f".{ext}" not in IMAGE_EXTS:
                        pix = pymupdf.Pixmap(doc, xref)
                        if pix.colorspace and pix.colorspace.n > 3:
                            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                        ext, content = "png", pix.tobytes("png")
                    path = out_dir / f"pdf_{tag}_{xref:04d}.{ext}"
                    if path.exists():
                        if path.is_symlink() or path.read_bytes() != content:
                            raise FileExistsError("候选文件已存在但内容不同，不覆盖")
                    else:
                        path.write_bytes(content)
                    saved.append(str(path))
    return {"saved": saved, "n_candidates": len(saved), "n_rejected": 0,
            "note": "全部为待人工选择的候选，导出不代表带提示或已确认。"}


def candidate_images(patient_dir) -> list[dict]:
    d = Path(patient_dir).resolve()
    review = load_review(d)
    out, seen = [], set()
    for folder in (d / "ref", d / CANDIDATE_DIR):
        for p in sorted(folder.glob("*")):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            p, img = _load_image(d, p)
            digest = _digest(p)
            if digest in seen:
                continue
            seen.add(digest)
            key = p.relative_to(d).as_posix()
            state = review["images"].get(key, {})
            if state and state.get("sha256") != digest:
                state = {"stale": True}
            out.append({"image": key, "width": img.shape[1], "height": img.shape[0],
                        "sha256": digest, "suggestion": suggest_roi(img), "review": state})
    return out


def load_review(patient_dir) -> dict:
    p = Path(patient_dir) / REVIEW_FILE
    if not p.exists():
        return {"v": 1, "images": {}}
    if p.is_symlink():
        raise ValueError("前处理配置不能是符号链接")
    try:
        state = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError("前处理配置损坏，请人工核查") from e
    if (not isinstance(state, dict) or state.get("v") != 1 or not isinstance(state.get("images"), dict)
            or any(not isinstance(k, str) or not isinstance(v, dict) for k, v in state.get("images", {}).items())):
        raise ValueError("前处理配置结构非法")
    return state


def assess_roi(suggestion: dict, width: int, height: int, image: np.ndarray | None = None) -> dict:
    """评估机器 ROI 建议是否“看起来可信”。阈值未校准，失败只转人工，不当真值。

    侧边/顶栏检查按**整图内容**判断：只有图里确实存在黑边或顶栏特征时，
    才要求 ROI 裁掉它们；全幅超声帧不会仅因贴边被判不可信。
    """
    roi = suggestion.get("roi")
    reasons = []
    if roi is None:
        return {"credible": False, "roi": None, "reasons": ["roi_missing"],
                "thresholds": {"area": [ROI_AREA_MIN, ROI_AREA_MAX],
                               "top_max": ROI_TOP_MAX, "side_max": ROI_SIDE_MAX}}
    try:
        roi = validate_roi(roi, width, height)
    except ValueError as e:
        return {"credible": False, "roi": None, "reasons": [f"roi_invalid:{e}"],
                "thresholds": {"area": [ROI_AREA_MIN, ROI_AREA_MAX],
                               "top_max": ROI_TOP_MAX, "side_max": ROI_SIDE_MAX}}
    x1, y1, x2, y2 = roi
    area = (x2 - x1) * (y2 - y1) / max(width * height, 1)
    if area < ROI_AREA_MIN or area > ROI_AREA_MAX:
        reasons.append("roi_area_out_of_range")
    if min(x2 - x1, y2 - y1) < ROI_MIN_SIDE_PX:
        reasons.append("roi_too_small")
    if image is not None:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        top_band = gray[:max(1, int(0.06 * height)), :]
        # 顶栏：偏暗底 + 局部高亮文字，或彩色通道差明显
        top_dark = float(top_band.mean()) < 45
        top_bright_frac = float((top_band > 180).mean())
        has_top_bar = top_dark and top_bright_frac > 0.01
        if image.ndim == 3:
            b, g, r = (image[:max(1, int(0.06 * height)), :, i].astype(np.int16) for i in range(3))
            chroma = np.maximum(np.maximum(abs(r - g), abs(g - b)), abs(r - b))
            has_top_bar = has_top_bar or float((chroma > 40).mean()) > 0.02
        if has_top_bar and y1 / height < 0.04:
            reasons.append("roi_touches_top_bar")
        left = gray[:, :max(1, int(0.06 * width))]
        right = gray[:, max(0, width - max(1, int(0.06 * width))):]
        has_left_black = float(left.mean()) < 18 and float(left.std()) < 12
        has_right_black = float(right.mean()) < 18 and float(right.std()) < 12
        if has_left_black and x1 / width < ROI_SIDE_MAX:
            reasons.append("roi_includes_left_margin")
        if has_right_black and (width - x2) / width < ROI_SIDE_MAX:
            reasons.append("roi_includes_right_margin")
    return {"credible": not reasons, "roi": roi, "reasons": reasons, "area_frac": round(area, 4),
            "thresholds": {"area": [ROI_AREA_MIN, ROI_AREA_MAX],
                           "top_max": ROI_TOP_MAX, "side_max": ROI_SIDE_MAX,
                           "note": "uncalibrated empirical rules; content-aware margins"}}


def auto_evaluate_image(patient_dir, image, *, sha256=None) -> dict:
    """对单张候选图做自动筛选，不写人工确认字段，不覆盖既有标注。

    状态：
    - machine_auto：ROI 可信 + 形态合格 + 唯一四点分组 → 出候选框；confirmation_source=machine_auto
    - needs_review：少点/多点/ROI 不可靠/分组歧义/形态存疑（仍返回检测证据供人看）
    - not_selected：零检出；不是确定无医生提示
    人工分支仍走 detect_review/save_review；两者来源字段不可混写。
    """
    p, img = _load_image(patient_dir, image)
    digest = _digest(p)
    if sha256 is not None and sha256 != digest:
        raise ValueError("图像内容已改变，请重新评估")
    h, w = img.shape[:2]
    suggestion = suggest_roi(img)
    roi_assess = assess_roi(suggestion, w, h, image=img)
    key = p.relative_to(Path(patient_dir).resolve()).as_posix()
    base = {"image": key, "width": w, "height": h, "sha256": digest,
            "suggestion": suggestion, "roi_assessment": roi_assess,
            "confirmation_source": None, "is_ground_truth": False,
            "algorithm_version": caliper.ALGORITHM_VERSION,
            "policy_version": AUTO_POLICY_VERSION}
    # 即使 ROI 不完全可信也在建议区域内检测，便于人工看点；不可信则不能 machine_auto。
    roi = roi_assess["roi"]
    if roi is None:
        return {**base, "status": "needs_review", "roi": None,
                "centers": [], "detections": [], "boxes": [], "groups": None,
                "n": 0, "reasons": ["roi_not_credible"] + roi_assess["reasons"],
                "note": "无有效区域建议，转人工；未调用凑点。"}
    result = caliper.detect_caliper_box(p, roi=roi)
    reasons = []
    if not roi_assess["credible"]:
        reasons.append("roi_not_credible")
        reasons.extend(roi_assess["reasons"])
    if result["status"] == "not_selected":
        status = "needs_review" if reasons else "not_selected"
        if not reasons:
            reasons = ["no_crosses_detected"]
        else:
            reasons.append("no_crosses_detected")
        return {**base, **{k: result[k] for k in
                           ("centers", "detections", "boxes", "n", "groups", "grouping")},
                "status": status, "note": result["note"],
                "roi": roi, "reasons": reasons, "confirmation_source": None}
    if result["status"] == "needs_review" or not roi_assess["credible"]:
        if result["status"] == "needs_review":
            reasons.append((result.get("grouping") or {}).get("reason") or "grouping_or_count")
        return {**base, **{k: result[k] for k in
                           ("centers", "detections", "boxes", "n", "groups", "grouping")},
                "status": "needs_review", "note": result["note"],
                "roi": roi, "reasons": reasons, "confirmation_source": None}
    groups = result.get("groups") or []
    packed = [{"id": f"G{k + 1}", "indices": g,
               "points": [list(result["centers"][i]) for i in g],
               "box": list(result["boxes"][k])}
              for k, g in enumerate(groups)]
    return {**base, "status": "machine_auto", "roi": roi,
            "centers": result["centers"], "detections": result["detections"],
            "boxes": result["boxes"], "groups": packed, "grouping": result.get("grouping"),
            "n": result["n"], "reasons": [], "confirmation_source": "machine_auto",
            "note": ("机器自动通过：ROI 可信且四点分组唯一。confirmation_source=machine_auto，"
                     "不是人工已确认，也不是独立真值。阈值未校准。")}


def auto_process_patient(patient_dir, *, extract=True) -> dict:
    """导出全部 PDF 嵌入图（可选）并对每张候选跑 auto_evaluate_image。只读评估，不改人工确认文件。"""
    d = Path(patient_dir).resolve()
    extracted = prepare_candidates(d) if extract else {"saved": [], "n_candidates": 0, "n_rejected": 0}
    images = candidate_images(d)
    results = [auto_evaluate_image(d, item["image"], sha256=item["sha256"]) for item in images]
    counts = {"machine_auto": 0, "needs_review": 0, "not_selected": 0}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"pid": d.name, "extracted": extracted, "n_candidates": len(results),
            "counts": counts, "results": results,
            "policy_version": AUTO_POLICY_VERSION,
            "algorithm_version": caliper.ALGORITHM_VERSION,
            "note": "自动结果仅供本机复核；未写入 selected/roi_confirmed/boxes_confirmed。"}


def detect_review(patient_dir, image, *, selected, roi, roi_confirmed, sha256=None) -> dict:
    """人工选图、确认 ROI 是硬门禁；未确认时连底层 detector 都不调用。"""
    if selected is not True:
        raise ValueError("请先人工选择带医生提示的图片")
    if roi_confirmed is not True:
        raise ValueError("请先人工确认机器建议或调整后的超声有效区域")
    p, img = _load_image(patient_dir, image)
    if sha256 is not None and sha256 != _digest(p):
        raise ValueError("图像内容已改变，请重新打开并确认区域")
    roi = validate_roi(roi, img.shape[1], img.shape[0])
    result = caliper.detect_caliper_box(p, roi=roi)
    return {**result, "image": p.relative_to(Path(patient_dir).resolve()).as_posix(),
            "roi": roi, "sha256": _digest(p), "is_ground_truth": False,
            "confirmation_source": "human_pending"}


def _confirmed_groups(centers, groups, rejected, roi, expected_groups):
    if not isinstance(centers, list) or not isinstance(groups, list) or not groups:
        raise ValueError("请确认测量组，每组四个十字；没有合法组时不能确认框")
    points = []
    for p in centers:
        if (not isinstance(p, (list, tuple)) or len(p) != 2 or any(
                not isinstance(v, Real) or isinstance(v, bool) or not math.isfinite(v) for v in p)):
            raise ValueError("十字中心必须是有限二维坐标")
        x, y = p
        if not (roi[0] <= x < roi[2] and roi[1] <= y < roi[3]):
            raise ValueError("十字中心必须位于确认的 ROI 内")
        points.append([float(x), float(y)])
    if len({tuple(p) for p in points}) != len(points):
        raise ValueError("十字中心不能重复")
    if (not isinstance(expected_groups, Integral) or isinstance(expected_groups, bool)
            or expected_groups <= 0 or len(groups) != expected_groups):
        raise ValueError("请明确本图测量组总数，并确认每组四点，不能遗漏整组")
    if any(not isinstance(g, list) or len(g) != 4 for g in groups):
        raise ValueError("每个测量组必须恰好四个点索引")
    if not isinstance(rejected, list):
        raise ValueError("排除点索引必须是列表")
    all_indices = rejected + [i for g in groups if isinstance(g, list) for i in g]
    if (any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(points) for i in all_indices)
            or len(set(all_indices)) != len(all_indices) or set(all_indices) != set(range(len(points)))):
        raise ValueError("所有候选点必须明确分组或明确排除，不能隐式取 Top4")
    # 保持底层分组接口的全部点恰好使用一次规则，已明确拒绝的点单独记账。
    used = [i for g in groups if isinstance(g, list) for i in g]
    index_map = {old: new for new, old in enumerate(used)}
    compact = [points[i] for i in used]
    mapped = [[index_map[i] for i in g] for g in groups]
    boxes = caliper.crosses_to_boxes(compact, mapped)
    return [{"id": f"G{k + 1}", "indices": g, "points": [points[i] for i in g],
             "box": list(boxes[k])} for k, g in enumerate(groups)]


def save_review(patient_dir, image, *, selected, roi=None, roi_confirmed=False,
                centers=None, groups=None, rejected=None, expected_groups=None,
                boxes_confirmed=False, sha256=None, point_source="machine", reviewer="user") -> dict:
    d = Path(patient_dir).resolve()
    p, img = _load_image(d, image)
    digest = _digest(p)
    if sha256 is not None and sha256 != digest:
        raise ValueError("原图内容已改变，请重新确认")
    if type(selected) is not bool or type(roi_confirmed) is not bool or type(boxes_confirmed) is not bool:
        raise ValueError("选择与确认状态必须是明确的布尔值")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("需要记录确认来源")
    if point_source not in ("machine", "human_corrected"):
        raise ValueError("point_source 必须为 machine 或 human_corrected")
    if (roi_confirmed or boxes_confirmed) and not selected:
        raise ValueError("未选图不能确认 ROI 或框")
    if boxes_confirmed and not roi_confirmed:
        raise ValueError("确认框之前必须确认 ROI")
    checked_roi = validate_roi(roi, img.shape[1], img.shape[0]) if roi is not None else None
    if roi_confirmed and checked_roi is None:
        raise ValueError("确认 ROI 时必须提供区域")
    centers, groups, rejected = centers or [], groups or [], rejected or []
    checked = _confirmed_groups(centers, groups, rejected, checked_roi, expected_groups) if boxes_confirmed else []
    entry = {"selected": selected, "roi": checked_roi, "roi_confirmed": roi_confirmed,
             "boxes_confirmed": boxes_confirmed, "centers": centers if boxes_confirmed else [],
             "groups": checked, "rejected_indices": rejected if boxes_confirmed else [],
             "expected_groups": expected_groups if boxes_confirmed else None,
             "sha256": digest, "point_source": point_source, "reviewer": reviewer,
             "confirmed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "algorithm_version": caliper.ALGORITHM_VERSION, "is_ground_truth": False}
    state = load_review(d)
    state["images"][p.relative_to(d).as_posix()] = entry
    atomic_write_text(d / REVIEW_FILE, json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False))
    return {"config_path": str(d / REVIEW_FILE), "review": entry}


def reference_images(patient_dir) -> list[str]:
    """有复核配置时只返回明确选中且内容未变的图；旧 ref 兼容仅用于手工给框。"""
    d = Path(patient_dir).resolve()
    if not (d / REVIEW_FILE).exists():
        return [str(p.resolve()) for p in sorted((d / "ref").glob("*"))
                if p.suffix.lower() in IMAGE_EXTS and p.is_file() and p.resolve().is_relative_to(d)]
    out = []
    for name, entry in load_review(d)["images"].items():
        if entry.get("selected") is True:
            p = resolve_image(d, name)
            if entry.get("sha256") == _digest(p):
                out.append(str(p))
    return out


def confirmed_reference(patient_dir, image=None) -> tuple[Path, dict]:
    d = Path(patient_dir).resolve()
    state = load_review(d)
    if image is None:
        options = [name for name, s in state["images"].items() if s.get("selected") is True]
        if len(options) != 1:
            raise ValueError("请先 ref-review 人工选提示图；多张已选图需明确 ref_image")
        image = options[0]
    p, img = _load_image(d, image)
    entry = state["images"].get(p.relative_to(d).as_posix(), {})
    if entry.get("selected") is not True or entry.get("roi_confirmed") is not True:
        raise ValueError("请先 ref-review 人工选提示图并确认超声有效区域")
    if entry.get("sha256") != _digest(p):
        raise ValueError("参照图已改变，旧确认失效，请重新 ref-review")
    roi = validate_roi(entry.get("roi"), img.shape[1], img.shape[0])
    if entry.get("boxes_confirmed") is not True or not entry.get("groups"):
        raise ValueError("请先 ref-review 确认十字点和每组四点的测量分组")
    checked = _confirmed_groups(entry.get("centers"), [g["indices"] for g in entry["groups"]],
                                entry.get("rejected_indices"), roi, entry.get("expected_groups"))
    if checked != entry["groups"]:
        raise ValueError("确认配置的点位、分组或框不一致，请重新复核")
    return p, entry
