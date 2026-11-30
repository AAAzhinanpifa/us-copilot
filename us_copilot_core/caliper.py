"""在已确认 ROI 内检测测量十字，并返回待人工确认的候选框。

局部白色对比/青色 mask 配合多尺度四臂匹配；允许中心断开，颜色本身
不是十字判据。未在带完整人工真值的真实影像上验证准确度。
"""
from numbers import Integral, Real
from pathlib import Path

import cv2
import numpy as np
from .review_image_io import imread as review_imread, imwrite as review_imwrite

# 保留旧调用方的常量导入；不再用亮核阈值或碎片聚类进行检测。
BRIGHT_THRESH = 200
CLUSTER_GAP = 12
X_MARGIN = (0.08, 0.88)
Y_TOP_MARGIN = 0.10
ALGORITHM_VERSION = "four-arm-multiscale-v3"
# 自动分组/自动通过的阈值均为未校准经验规则，不是独立真值。
GROUP_CORNER_REL = 0.22      # 四点相对外接框四角的最大残差 / 对角线
GROUP_SEP_REL = 0.35         # 两组中心距需大于较大组对角线的此比例，否则视为粘连/歧义
GROUP_SCORE_GAP = 0.08       # 次优首组与最优首组分差小于此 → 分组歧义
# 三点补第四点：只在平行四边形顶点附近复检，不把几何点本身当成检出。
COMPLETE_SEARCH_REL = 0.40
COMPLETE_SEARCH_PX = (18, 36)
COMPLETE_SCORE_RATIO = 0.55   # 相对三个已知点臂对比的下限
COMPLETE_SCORE_MIN = 40.0     # 绝对灰度差下限，避免空白处噪声过线


def _crop_image(image, roi):
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("image 必须是灰阶或 BGR ndarray")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError("彩色 image 必须有三个 BGR 通道")
    if not image.shape[0] or not image.shape[1]:
        raise ValueError("image 不能为空")
    if (not np.issubdtype(image.dtype, np.number)
            or np.iscomplexobj(image) or not np.isfinite(image).all()
            or image.min() < 0 or image.max() > 255):
        raise ValueError("image 像素必须是 0 到 255 的有限数值")
    height, width = image.shape[:2]
    if roi is None:
        return image.astype(np.uint8, copy=False), 0, 0
    try:
        valid = (len(roi) == 4 and all(
            isinstance(v, Real) and not isinstance(v, (bool, np.bool_))
            and np.isfinite(v) for v in roi))
    except TypeError:
        valid = False
    if not valid:
        raise ValueError("roi 必须是 [x1, y1, x2, y2] 有限坐标")
    x1, y1, x2, y2 = roi
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("roi 必须在原图内且具有正面积")
    # 半开区域；只保留像素坐标位于显式 ROI 内的点。
    x1, y1, x2, y2 = (int(np.ceil(v)) for v in roi)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("roi 内没有可用像素")
    return image[y1:y2, x1:x2].astype(np.uint8, copy=False), x1, y1


def _four_arm_template(radius, thickness, inner, diagonal):
    outer = radius + max(4, thickness + 2, round(radius * 0.3))
    size = 2 * outer + 1
    directions = ((-1, -1), (1, -1), (-1, 1), (1, 1)) if diagonal else (
        (-1, 0), (1, 0), (0, -1), (0, 1))
    arms = []
    guards = []
    allowed = np.zeros((size, size), np.uint8)
    for dx, dy in directions:
        arm = np.zeros_like(allowed)
        cv2.line(arm, (outer + dx * inner, outer + dy * inner),
                 (outer + dx * radius, outer + dy * radius), 1, thickness)
        arms.append(arm.astype(bool))
        # 臂端外还连续发亮通常是标尺/文字笔画，不能当独立测量十字。
        guard = np.zeros_like(allowed)
        start = radius + (thickness + 1) // 2 + 2
        cv2.line(guard, (outer + dx * start, outer + dy * start),
                 (outer + dx * outer, outer + dy * outer), 1, 1)
        guards.append(guard.astype(bool))
        cv2.line(allowed, (outer, outer),
                 (outer + dx * (radius + 1), outer + dy * (radius + 1)),
                 1, thickness + 2)
    cv2.circle(allowed, (outer, outer), inner, 1, -1)
    positive = np.logical_or.reduce(arms).astype(np.float32)
    off_arm = np.zeros_like(allowed)
    off_directions = ((-1, 0), (1, 0), (0, -1), (0, 1)) if diagonal else (
        (-1, -1), (1, -1), (-1, 1), (1, 1))
    distance = round(radius * (0.85 if diagonal else 0.65))
    for dx, dy in off_directions:
        cv2.circle(off_arm, (outer + dx * distance, outer + dy * distance),
                   max(1, thickness // 3), 1, -1)
    return outer, arms, allowed.astype(bool), positive, guards, off_arm.astype(bool)


def _matched_centers(mask, gray, radius, diagonal, white):
    """四臂覆盖、对称与局部形状纯度共同验证，拒绝文字的单臂交点。"""
    matches = []
    thicknesses = (1, 2, 3) if radius < 12 else (1, 2, 3, 5, 8)
    for thickness in thicknesses:
        if radius < 2.4 * thickness:
            continue
        for fraction in (0.25, 0.5):
            inner = max(2, round(radius * fraction))
            outer, arms, allowed, positive, guards, off_arm = _four_arm_template(
                radius, thickness, inner, diagonal)
            size = positive.shape[0]
            if min(mask.shape) < size:
                continue
            scores = cv2.matchTemplate(mask, positive, cv2.TM_CCORR) / positive.sum()
            peaks = (scores >= 0.84) & (scores >= cv2.dilate(scores, np.ones((3, 3), np.uint8)))
            ys, xs = np.where(peaks)
            for y, x in zip(ys, xs):
                patch = mask[y:y + size, x:x + size].astype(bool)
                coverage = np.array([patch[arm].mean() for arm in arms])
                if coverage.min() < 0.72 or coverage.min() / coverage.max() < 0.8:
                    continue
                foreground = np.count_nonzero(patch)
                purity = np.count_nonzero(patch & allowed) / max(foreground, 1)
                min_purity = 0.75 if not patch[outer, outer] else 0.8
                guard_coverage = [patch[guard].mean() for guard in guards]
                if (purity < min_purity or patch[off_arm].mean() > 0.3
                        or np.mean(guard_coverage) > 0.3
                        or (not diagonal and max(guard_coverage) > 0.5)):
                    continue
                if white:
                    local = gray[y:y + size, x:x + size]
                    signal = local[patch & (positive > 0)]
                    background = local[~allowed]
                    if (not signal.size or not background.size
                            or float(np.median(signal)) - float(np.median(background)) < 20):
                        continue
                # 相对臂的质心应围绕同一中心，避免平台峰选到粗笔画边缘。
                py, px = np.where(patch & (positive > 0))
                offset = np.hypot(px.mean() - outer, py.mean() - outer)
                if offset > max(1.5, radius * 0.15):
                    continue
                score = float(coverage.mean() * purity - 0.1 * offset / radius)
                matches.append((score, int(x + outer), int(y + outer), radius))
    return matches


def detect_cross_detections(image: np.ndarray, roi=None) -> list[dict]:
    """检测灰阶/BGR 十字，返回原图坐标及形态证据；roi 为半开 [x1,y1,x2,y2]。

    每项含 x/y/radius/style(x|+)/score/color(white|cyan)。允许同图混合样式。
    显式 ROI 在生成 mask/候选前裁剪；roi=None 才保留旧 X/Y 边缘限制。
    """
    crop, offset_x, offset_y = _crop_image(image, roi)
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if crop.ndim == 3:
        b, g, r = (crop[:, :, i].astype(np.int16) for i in range(3))
        cyan = ((b - r >= 35) & (g - r >= 35) & (b >= 60) & (g >= 60)).astype(np.float32)
        neutral = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16) <= 45
    else:
        cyan = None
        neutral = np.ones(gray.shape, bool)
    smooth_gray = cv2.GaussianBlur(gray, (3, 3), 0)
    near_cyan = (cv2.dilate(cyan, np.ones((5, 5), np.uint8)) > 0) if cyan is not None else None
    matches = []
    # 零补 mask 只用于匹配窗口，不读取 ROI 外像素，也不凭空补十字臂。
    padding = 44
    match_gray = cv2.copyMakeBorder(gray, padding, padding, padding, padding, cv2.BORDER_REPLICATE)
    for radius in (4, 6, 8, 10, 12, 16, 20, 24, 32):
        if min(gray.shape) < 2 * radius + 1:
            continue
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 5,) * 2)
        source = smooth_gray if radius >= 12 else gray
        background = cv2.morphologyEx(source, cv2.MORPH_OPEN, kernel).astype(np.float32)
        peak = cv2.dilate(source, kernel).astype(np.float32)
        contrast = source.astype(np.float32) - background
        for cutoff in ((0.6, 0.72) if radius >= 12 else (0.6,)):
            white = (neutral & (contrast >= 20) & (contrast >= cutoff * (peak - background))).astype(np.float32)
            if white.any():
                white_pad = np.pad(white, padding)
                for diagonal in (True, False):
                    for score, x, y, rad in _matched_centers(
                            white_pad, match_gray, radius, diagonal, True):
                        matches.append((score, x, y, rad, "x" if diagonal else "+", "white"))
        if cyan is not None and cyan.any():
            # 反锯齿/高亮中心可能变白；亮度筛选的第二 mask 抑制有色光晕。
            colored = np.maximum(cyan, white * near_cyan)
            bright_color = ((cyan.astype(bool) | (neutral & near_cyan))
                            & (contrast >= 20) & (contrast >= 0.72 * (peak - background))).astype(np.float32)
            for color_mask in (colored, bright_color):
                for score, x, y, rad in _matched_centers(
                        np.pad(color_mask, padding), match_gray, radius, False, False):
                    lx, ly = x - padding, y - padding
                    local_cyan = cyan[max(0, ly - radius):ly + radius + 1,
                                      max(0, lx - radius):lx + radius + 1]
                    if local_cyan.sum() >= radius * 2:
                        matches.append((score, x, y, rad, "+", "cyan"))
    selected = []
    for score, x, y, radius, style, color in sorted(matches, reverse=True):
        x, y = x - padding, y - padding
        if not (0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]):
            continue
        cx, cy = x + offset_x, y + offset_y
        if roi is None and (not X_MARGIN[0] * image.shape[1] < cx < X_MARGIN[1] * image.shape[1]
                            or cy < Y_TOP_MARGIN * image.shape[0]):
            continue
        if any(np.hypot(x - sx, y - sy) <= max(3, 0.6 * max(radius, sr))
               for sx, sy, sr, *_ in selected):
            continue
        selected.append((x, y, radius, style, color, score))
    selected.sort(key=lambda t: (t[1] + offset_y, t[0] + offset_x))
    return [{"x": x + offset_x, "y": y + offset_y, "radius": radius,
             "style": style, "color": color, "score": round(float(score), 4)}
            for x, y, radius, style, color, score in selected]


def detect_cross_centers(image: np.ndarray, roi=None) -> list[tuple[int, int]]:
    """兼容旧接口：仅返回 (x, y) 原图坐标。"""
    return [(d["x"], d["y"]) for d in detect_cross_detections(image, roi=roi)]


def _assign_residual(points, targets) -> float:
    unused = list(points)
    residual = 0.0
    for target in targets:
        i = min(range(len(unused)), key=lambda k: np.hypot(unused[k][0] - target[0],
                                                           unused[k][1] - target[1]))
        residual = max(residual, float(np.hypot(unused[i][0] - target[0],
                                                unused[i][1] - target[1])))
        unused.pop(i)
    return residual


def _group_rectangle_score(points) -> float | None:
    """四点是否像一次测量的两端径：优先边中点（左右上下），其次四角。

    超声卡尺常见是长短径端点，落在外接框四边中点附近，而不是矩形四角。
    返回 0~1 分；非法面积或残差过大时为 None。
    """
    if len(points) != 4:
        return None
    xs, ys = zip(*points)
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    if x1 >= x2 or y1 >= y2:
        return None
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    mid_sides = [(x1, my), (x2, my), (mx, y1), (mx, y2)]
    corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
    diag = float(np.hypot(x2 - x1, y2 - y1))
    if diag <= 0:
        return None
    residual = min(_assign_residual(points, mid_sides), _assign_residual(points, corners))
    if residual > GROUP_CORNER_REL * diag:
        return None
    return 1.0 - residual / diag


def suggest_groups(centers) -> dict:
    """在全部点上寻找唯一可信的四点测量分组；不做 Top4 凑点，不强求同样式。

    返回 {"unique": bool, "groups": list[list[int]]|None, "boxes": [...], "reason": str|None}。
    阈值是未校准经验规则；多组歧义时 unique=False，调用方必须转人工。
    """
    try:
        points = [tuple(p) for p in centers]
        valid = all(len(p) == 2 and all(
            isinstance(v, Real) and not isinstance(v, (bool, np.bool_))
            and np.isfinite(v) for v in p) for p in points)
        valid = valid and len(set(points)) == len(points)
    except (TypeError, ValueError):
        valid = False
    if not valid:
        return {"unique": False, "groups": None, "boxes": [], "reason": "invalid_centers"}
    n = len(points)
    if n == 0:
        return {"unique": True, "groups": [], "boxes": [], "reason": "no_crosses"}
    if n % 4 != 0:
        return {"unique": False, "groups": None, "boxes": [],
                "reason": "count_not_multiple_of_4"}
    from itertools import combinations

    def candidates(indices):
        out = []
        for combo in combinations(indices, 4):
            score = _group_rectangle_score([points[i] for i in combo])
            if score is None:
                continue
            xs, ys = zip(*(points[i] for i in combo))
            box = (min(xs), min(ys), max(xs), max(ys))
            diag = float(np.hypot(box[2] - box[0], box[3] - box[1]))
            # 测量组应紧凑；跨组“假矩形”对角线大，排序时靠后。
            out.append((score, -diag, list(combo), box, diag))
        out.sort(reverse=True)
        return [(s, g, b, d) for s, _, g, b, d in out]

    def partitions(remaining, chosen, first_gap_checked):
        if not remaining:
            return [chosen]
        opts = candidates(remaining)
        if not opts:
            return [] if chosen else ["__no_geometry__"]
        best_score, _, _, best_diag = opts[0]
        # 仅考察分数接近且尺度相近的首组；跨组大框不参与歧义。
        close = [o for o in opts
                 if best_score - o[0] <= GROUP_SCORE_GAP and o[3] <= best_diag * 1.5]
        if not first_gap_checked and len(close) > 1:
            variants = []
            for score, group, box, diag in close[:6]:
                rest = [i for i in remaining if i not in group]
                if any(box[0] <= points[i][0] <= box[2] and box[1] <= points[i][1] <= box[3]
                       for i in rest):
                    continue
                for part in partitions(rest, chosen + [(group, box)], True):
                    variants.append(part)
            norms = {tuple(sorted(tuple(sorted(g)) for g, _ in part)) for part in variants}
            if not variants or len(norms) > 1:
                return ["__ambiguous__"]
            # 不同首组顺序可能重复同一分区，只保留一份。
            return [variants[0]]
        score, group, box, diag = opts[0]
        rest = [i for i in remaining if i not in group]
        if any(box[0] <= points[i][0] <= box[2] and box[1] <= points[i][1] <= box[3]
               for i in rest):
            return []
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        for prev, pbox in chosen:
            pcx = (pbox[0] + pbox[2]) / 2
            pcy = (pbox[1] + pbox[3]) / 2
            pdiag = float(np.hypot(pbox[2] - pbox[0], pbox[3] - pbox[1]))
            if np.hypot(cx - pcx, cy - pcy) < GROUP_SEP_REL * max(diag, pdiag):
                return []
        return partitions(rest, chosen + [(group, box)], True)

    parts = partitions(list(range(n)), [], False)
    if parts == ["__ambiguous__"]:
        return {"unique": False, "groups": None, "boxes": [], "reason": "ambiguous_grouping"}
    if parts == ["__no_geometry__"] or not parts:
        return {"unique": False, "groups": None, "boxes": [], "reason": "not_caliper_geometry"}
    if len(parts) != 1:
        return {"unique": False, "groups": None, "boxes": [], "reason": "ambiguous_grouping"}
    groups = [g for g, _ in parts[0]]
    boxes = [b for _, b in parts[0]]
    return {"unique": True, "groups": groups, "boxes": boxes, "reason": None}


def crosses_to_boxes(centers, groups=None) -> list[tuple[int, int, int, int]]:
    """四点形成一个候选外接框；多组必须显式提供零基索引，不猜分组。

    无 groups 时仅恰好四个互异有限点、正面积才返回框，否则 []。
    显式 groups 中每组四点，所有点必须且只能使用一次；非法抛 ValueError。
    """
    try:
        points = [tuple(p) for p in centers]
        valid = all(len(p) == 2 and all(
            isinstance(v, Real) and not isinstance(v, (bool, np.bool_))
            and np.isfinite(v) for v in p) for p in points)
        valid = valid and len(set(points)) == len(points)
    except (TypeError, ValueError):
        valid = False
    if not valid:
        if groups is not None:
            raise ValueError("centers 必须是互异的有限二维点")
        return []
    if groups is None:
        if len(points) != 4:
            return []
        groups = [list(range(4))]
        explicit = False
    else:
        explicit = True
    try:
        if not isinstance(groups, list) or any(not isinstance(g, list) or len(g) != 4 for g in groups):
            raise ValueError("groups 必须是每组恰好四个索引的 list[list]")
        indices = [i for group in groups for i in group]
        if (any(not isinstance(i, Integral) or isinstance(i, (bool, np.bool_))
                or not 0 <= i < len(points) for i in indices)
                or len(indices) != len(points) or len(set(indices)) != len(indices)):
            raise ValueError("分组索引必须合法、互异，并使用全部 centers")
        boxes = []
        for group in groups:
            xs, ys = zip(*(points[i] for i in group))
            box = (min(xs), min(ys), max(xs), max(ys))
            if box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError("每组候选框必须具有有效二维面积")
            boxes.append(box)
        return boxes
    except (TypeError, ValueError) as exc:
        if explicit:
            raise ValueError(str(exc)) from exc
        return []


def _arm_contrast(gray: np.ndarray, x: int, y: int, radius: int, diagonal: bool) -> float:
    """十字臂上的灰度减去非臂方向。亮带上的标记对比度低，但臂与邻域的差仍在。"""
    directions = ((-1, -1), (1, -1), (-1, 1), (1, 1)) if diagonal else (
        (-1, 0), (1, 0), (0, -1), (0, 1))
    off = ((-1, 0), (1, 0), (0, -1), (0, 1)) if diagonal else (
        (-1, -1), (1, -1), (-1, 1), (1, 1))
    gap = max(2, radius // 3)
    h, w = gray.shape[:2]

    def mean_along(dirs):
        vals = []
        for dx, dy in dirs:
            for step in range(gap, radius + 1):
                xx, yy = int(round(x + dx * step)), int(round(y + dy * step))
                if 0 <= xx < w and 0 <= yy < h:
                    vals.append(float(gray[yy, xx]))
        return float(np.mean(vals)) if vals else 0.0

    return mean_along(directions) - mean_along(off)


def _parallelogram_fourth(points) -> list[tuple[float, float]]:
    """三个顶点补成平行四边形的三种可能第四点（哪一点是对角未知）。"""
    (ax, ay), (bx, by), (cx, cy) = points
    return [(bx + cx - ax, by + cy - ay),
            (ax + cx - bx, ay + cy - by),
            (ax + bx - cx, ay + by - cy)]


def _best_cross_near(gray: np.ndarray, pred, search_r: int, arm_r: int):
    px, py = pred
    h, w = gray.shape[:2]
    best = None
    for y in range(max(0, int(py) - search_r), min(h, int(py) + search_r + 1)):
        for x in range(max(0, int(px) - search_r), min(w, int(px) + search_r + 1)):
            if (x - px) ** 2 + (y - py) ** 2 > search_r ** 2:
                continue
            diag = _arm_contrast(gray, x, y, arm_r, True)
            ortho = _arm_contrast(gray, x, y, arm_r, False)
            score = diag if diag >= ortho else ortho
            if best is None or score > best[0]:
                best = (score, x, y, "x" if diag >= ortho else "+")
    return best


def complete_fourth_point(image: np.ndarray, detections: list[dict], roi=None) -> dict | None:
    """缺 1 个点（总数 mod 4 = 3）时，在平行四边形顶点附近复检第四个十字。

    返回的点必须是附近真实的臂对比峰，且不与已有点重合。几何顶点本身不会被写入。
    多个候选都够强时返回 None，留给人工。
    """
    n = len(detections)
    if n < 3 or n > 11 or n % 4 != 3:
        return None
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    from itertools import combinations
    known = []
    for det in detections:
        radius = int(det.get("radius") or 8)
        diagonal = det.get("style") != "+"
        known.append(_arm_contrast(gray, int(det["x"]), int(det["y"]), max(4, radius), diagonal))
    baseline = float(np.median(known)) if known else 0.0
    floor = max(COMPLETE_SCORE_MIN, COMPLETE_SCORE_RATIO * baseline)
    existing = [(int(d["x"]), int(d["y"])) for d in detections]
    found = []
    for combo in combinations(range(n), 3):
        pts = [(detections[i]["x"], detections[i]["y"]) for i in combo]
        dists = [float(np.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]))
                 for a, b in ((0, 1), (0, 2), (1, 2))]
        if min(dists) < 8:
            continue
        search_r = int(np.clip(COMPLETE_SEARCH_REL * float(np.median(dists)), *COMPLETE_SEARCH_PX))
        arm_r = int(np.median([detections[i].get("radius") or 8 for i in combo]))
        arm_r = int(np.clip(arm_r, 4, 16))
        for pred in _parallelogram_fourth(pts):
            if roi is not None and not (roi[0] <= pred[0] < roi[2] and roi[1] <= pred[1] < roi[3]):
                continue
            hit = _best_cross_near(gray, pred, search_r, arm_r)
            if hit is None or hit[0] < floor:
                continue
            score, x, y, style = hit
            if any(np.hypot(x - ex, y - ey) <= max(8, 0.6 * arm_r) for ex, ey in existing):
                continue
            found.append((score, x, y, style, arm_r, pred))
    if not found:
        return None
    found.sort(reverse=True)
    best = found[0]
    if any(np.hypot(best[1] - other[1], best[2] - other[2]) > 10 and other[0] >= best[0] * 0.9
           for other in found[1:]):
        return None
    score, x, y, style, arm_r, pred = best
    return {"x": int(x), "y": int(y), "radius": int(arm_r), "style": style, "color": "recovered",
            "score": round(min(1.0, score / 255.0), 4),
            "recovered": True, "arm_contrast": round(float(score), 1),
            "predicted_from": [round(float(pred[0]), 1), round(float(pred[1]), 1)]}


def detect_caliper_box(image_path: str | Path, roi=None, groups=None) -> dict:
    """本地读取 BGR；返回点/框/形态证据。成功也只是候选，不是完整性或准确度真值。

    groups 显式给出时严格按 crosses_to_boxes 校验。
    groups=None 时尝试 suggest_groups：唯一可信才出框，歧义/数量不对 → needs_review；
    零检出 → not_selected（暂不入选，不是确定无医生提示）。
    """
    image = review_imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"读图失败: {image_path}")
    detections = detect_cross_detections(image, roi=roi)
    recovered = None
    if groups is None:
        recovered = complete_fourth_point(image, detections, roi=roi)
        if recovered is not None:
            detections = detections + [recovered]
            detections.sort(key=lambda d: (d["y"], d["x"]))
    centers = [(d["x"], d["y"]) for d in detections]
    grouping = None
    if groups is not None:
        boxes = crosses_to_boxes(centers, groups=groups)
        status = "candidate" if boxes else "needs_review"
        note = ("仅为十字测量候选框，点位、完整性及测量分组仍需人工确认。" if boxes else
                "未形成合法四点测量组；请复核十字点、确认区域及分组，不自动补点或混组。")
    elif not centers:
        boxes, status = [], "not_selected"
        note = "未检出十字；记为暂不入选，不是确定无医生提示。保留原图供抽查。"
    else:
        grouping = suggest_groups(centers)
        if grouping["unique"] and grouping["groups"]:
            boxes = grouping["boxes"]
            groups = grouping["groups"]
            status = "candidate"
            note = ("机器给出唯一四点分组候选框；阈值未校准，不是独立真值。"
                    "允许同组混合样式，未做 Top4 凑点。")
            if recovered is not None:
                note += " 其中一点是在三个已检出点的平行四边形顶点附近复检到的，不是按几何坐标补出来的。"
        else:
            boxes, status = [], "needs_review"
            note = (f"未能自动形成唯一四点测量组（{grouping['reason']}）；"
                    "请人工复核点位/分组，不自动补点或凭总数拼框。")
    return {"centers": centers, "detections": detections, "boxes": boxes, "n": len(centers),
            "groups": groups, "grouping": grouping, "status": status, "note": note,
            "recovered": recovered, "algorithm_version": ALGORITHM_VERSION}
