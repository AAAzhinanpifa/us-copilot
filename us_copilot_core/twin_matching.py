"""孪生帧配对与差分标记（纯 core，供 folder_pipeline 编排）。

规则来源：docs/一键标注流水线_入口与分流规则_20261123.md §3 C/D 步与
AGENTS.md 2026-11-20 实测：真正的无十字原图是"测量前几秒存的孪生帧"，
判据是**差异稀疏**（中心区差值中位数与 p90=0，差 >12 像素占比 <0.5%），
不是相关系数；相关系数只可作召回辅助，本实现召回只按尺寸+时间戳邻近，
不使用相关系数决定配对。

孪生 ≠ 副本：frac_gt12==0 是同一张图的两份副本（含 PDF 嵌入件副本），
status="duplicate"，绝不算孪生、不进训练集。

本模块所有阈值均为候选启发式，**未经真值验证**，只作机器候选，
不构成配对/标记检测准确率的声明。
"""
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import qc
from .caliper import _arm_contrast
from .reference import suggest_roi
from .review_image_io import imread as review_imread, imwrite as review_imwrite

# --- 非超声图"可选提示"（2026-11-25 撤销自动排除；阈值粗、未经真实图校准）---
# 只写报告的 non_ultrasound_hint 供人终审参考，**不进 excluded、不拦流程**。
# 撤销原因：自动闸门误杀有效图（P204 20211027140307444 全图暗 0.7201 压线过 0.70，
# 中央区暗 0.373、std 35.1，有病灶；77 张排除中 21 张疑似误杀）。
NON_US_BRIGHT_PIX = 220           # 亮像素阈值（文字报告白底）
NON_US_BRIGHT_FRAC = 0.25         # 亮像素占比 > 此值 → exclude_non_ultrasound（文字报告）
NON_US_DARK_PIX = 40              # 暗像素阈值（黑边/空图）
NON_US_DARK_FRAC = 0.70           # 暗像素占比 > 此值 → exclude_non_ultrasound（黑边/空图）
NON_US_BRIGHT_REVIEW = 0.15       # 亮像素异常但未达排除阈值 → needs_review（拿不准不静默丢）
NON_US_DARK_REVIEW = 0.55         # 暗像素偏多 + 纹理近零（近似空白图）→ needs_review
NON_US_FLAT_STD = 4.0             # "纹理近零"的灰度标准差上限（真实超声纹理远高于此）

# --- 阈值（候选启发式，未经真值验证；只作候选信号，不自动判死）---
CHROMA = qc.COLOR_CHROMA          # 复用 qc 的彩色判据：三通道最大差 > 40 算"有颜色"
WARM_MARGIN = 15                  # R-B > 此值算暖色；B-R > 此值算青色（caliper/界面）
COLOR_FRAC_EXCLUDE = 0.005        # 彩色像素占比 ≥ 0.5% 且过半是暖色 → exclude_color
WARM_FRAC_EXCLUDE = 0.5           # 彩色像素中暖色占比 ≥ 此值才直接排除
COLOR_FRAC_REVIEW = 0.004         # 有颜色但不足以上 → needs_review（青色十字通常 < 0.4%）
TWIN_DT_MAX = 60.0                # 时间戳邻近召回：|Δt| ≤ 60s
ROI_IOU_MIN = 0.5                 # 两图 ROI 交集占比如此以下视为构图不同，跳过该对
SPARSE_FRAC_MAX = 0.005           # 孪生判据：差 >12 像素占比 < 0.5%
SPARSE_CENTER = (0.1, 0.9)        # 中心区（中位数/p90 在此区域上算，避开边缘界面差异）
DIFF_THRESH = 12                  # 差分阈值（与孪生判据同口径）
MIN_BLOCK_AREA = 6                # 差分小块最小面积，去孤立噪声
MARK_CLUSTER_GAP = 12             # 邻近块聚成标记的最大间距（中心断开的 × 各块间距 ~5px）
MAX_MARK_EXTENT = 25              # 一个标记聚类后外接框边长上限（实测真十字 ≤24；超过则是十字+字母粘连）
LETTER_PAIR_PX = 30               # 两个十字候选中心距 ≤ 此值 → 一个是十字、一个是旁侧字母
STRENGTH_RADIUS = 6               # 十字臂对比度（caliper._arm_contrast）取样半径
STRENGTH_SEARCH_PX = 3            # 在候选中心 ±此范围内取最强臂对比
CROSS_MIN_SIDE, CROSS_MAX_SIDE = 6, 90    # 十字标记的外接框边长范围
CROSS_ASPECT = (0.5, 2.0)         # 十字标记外接框长宽比范围（刻度尺/文字条更细长）
CROSS_SYMMETRY_MIN = 0.55         # 标记块膨胀后绕中心 180° 自对称比例（JPEG 碎片真十字实测 ~0.62-0.94）
SYMMETRY_DILATE = 3               # 对称性检验前先膨胀的核宽（合并 JPEG/反锯齿碎片）
TEXT_ASPECT = 3.2                 # 长宽比超过此值视为文字/读数条
BOTTOM_TEXT_FRAC = 0.06           # 标记中心落在 ROI 底部此比例内 → 读数文字
LETTER_NEAR_PX = 60               # 距十字标记此范围内的非十字小块 → 旁侧字母
LETTER_MAX_SIDE = 20              # 旁侧字母判定：小块最大边长上限
LETTER_MAX_AREA = 90              # 旁侧字母判定：小块面积上限
EDGE_TEXT_PX = 16                 # 贴 ROI 左/右边缘的块 → 侧边标尺/界面元素，不算十字
GUARD_WARM_BLOB_MIN = 200        # 双保险：ROI 内暖色连通块面积下限（血流斑块是紧实块）
GUARD_THIN_ASPECT = 3.0          # 双保险：细长比超过此值且短边很小的暖色块是界面文字/logo
GUARD_THIN_MIN_SIDE = 12         # 双保险：细长判定的短边上限（实测 P004 底部橙色 logo 33×10）
GUARD_EDGE_FRAC = 0.12           # 双保险：暖色块贴 ROI 底部此比例 → 读数/界面带，不算血流
GUARD_EDGE_PX = 16               # 双保险：暖色块贴 ROI 左/右边缘此像素 → 界面元素，不算血流
GUARD_DIFF_WARM_MIN_PX = 30      # 双保险：差分区域内暖色像素绝对数下限
COOL_BLOB_MIN_AREA = 200         # 青/蓝色像素只有成"紧实大块"才算血流证据（面积下限）
COOL_BLOB_MIN_FILL = 0.3         # 紧实判定：连通块面积 / 外接框面积（细线、文字、十字远低于此）
UI_REPEAT_TOL_PX = 8             # 同一位置在多个配对中重复出现的容差（实测 P004 界面块 133,520 与 133,524）
UI_REPEAT_MIN_PAIRS = 2          # 至少在这么多个不同配对里重复才判界面元素
UNKNOWN_BLOCK_MIN_AREA = 30      # 面积 ≥ 此值的 unknown 才阻止出框/两标记（实测 P005 的 unknown 是面积 6–9 的文字碎屑，真十字 ≥129）
SIDE_STRENGTH_RATIO = 1.5        # 一侧十字臂对比度需 ≥ 另一侧此倍数，才认定它是带十字的测量帧
NEAR_MISS_FRAC_MAX = 0.02        # 差异占比 < 此值但没过稀疏判据的候选对记入 rejected（只报告，不自动配）


# ---------------------------------------------------------------------------
# A 步 / 双保险：暖色与彩色筛查
# ---------------------------------------------------------------------------

def _channels(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (img_bgr[..., i].astype(np.int16) for i in range(3))


def _cool_ui_mask(color_mask: np.ndarray, b: np.ndarray, r: np.ndarray) -> np.ndarray:
    """青/蓝色（B-R>WARM_MARGIN）里"不像血流"的像素：细线、文字、十字、小图标。

    实测 P004 有 12/37 帧仅因青色界面元素（彩色像素 89–100% 为青/蓝、暖色 0）
    而被转人工。蓝色血流是紧实大块，青色叠加物是细笔画；按连通块面积与
    填充率区分。紧实大块不在此返回（仍计入彩色，宁可转人工）。
    """
    cool = color_mask & ((b - r) > WARM_MARGIN)
    if not cool.any():
        return np.zeros(color_mask.shape, bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cool.astype(np.uint8))
    compact = np.zeros(n, bool)
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        bw, bh = int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT])
        compact[k] = (area >= COOL_BLOB_MIN_AREA and min(bw, bh) > GUARD_THIN_MIN_SIDE
                      and area / max(bw * bh, 1) >= COOL_BLOB_MIN_FILL)
    return cool & ~compact[labels]


def non_ultrasound_screen(img_bgr: np.ndarray) -> dict:
    """非超声图**可选提示**（规则文档 §3A，2026-11-25 撤销自动排除后）。

    只给报告写 non_ultrasound_hint，供人终审参考；**不进 excluded、不拦流程**：
    文字报告/黑边图照常走 ROI、配对、定位与分割，由人终审一键删除草稿。
    status 仍给 exclude_non_ultrasound / needs_review / pass 三档供提示使用，
    但调用方不得据此排除图像。阈值是粗启发式，误杀证据见文件顶部注释。
    """
    gray = img_bgr if img_bgr.ndim == 2 else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        raise ValueError("图像为空")
    bright = float((gray > NON_US_BRIGHT_PIX).mean())
    dark = float((gray < NON_US_DARK_PIX).mean())
    std = float(gray.std())
    if bright > NON_US_BRIGHT_FRAC:
        status, reason = "exclude_non_ultrasound", "bright_text_report"
    elif dark > NON_US_DARK_FRAC:
        status, reason = "exclude_non_ultrasound", "dark_border_or_blank"
    elif bright > NON_US_BRIGHT_REVIEW:
        status, reason = "needs_review", "bright_suspect"
    elif dark > NON_US_DARK_REVIEW and std < NON_US_FLAT_STD:
        status, reason = "needs_review", "dark_flat_suspect"
    else:
        status, reason = "pass", None
    return {"bright_frac": round(bright, 4), "dark_frac": round(dark, 4),
            "std": round(std, 2), "status": status, "reason": reason}


def color_screen(img_bgr: np.ndarray) -> dict:
    """暖色/彩色筛查（规则文档 §3 A）。

    只看中央区域（复用 qc.COLOR_CENTER 口径）：实测 P004 灰阶帧全图彩色占比
    4–5% 全来自边缘彩色界面边框，中央区仅 ~0.1%；全图口径会把整位患者的
    灰阶帧误拦。统计中央区彩色像素占比、最大彩色连通块面积/质心（质心为
    原图全坐标）、彩色像素中暖色占比（R-B>15；B-R>15 的青色 caliper 十字/
    界面图标与黑白不算暖色）。
    status ∈ "exclude_color" | "needs_review" | "pass"。
    阈值是候选启发式，未经真值验证：实测已有低于 1% 的明显彩色多普勒图，
    本函数只能挡"彩色占比高且明显偏暖"的情形，其余转人工。
    """
    if img_bgr.ndim == 2:
        return {"color_frac": 0.0, "n_color_px": 0, "n_cool_ui_px": 0, "largest_blob_area": 0,
                "largest_blob_center": None, "warm_frac": 0.0, "status": "pass"}
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("img_bgr 必须是灰阶或三通道 BGR ndarray")
    h, w = img_bgr.shape[:2]
    y1, y2 = int(h * qc.COLOR_CENTER[0]), int(h * qc.COLOR_CENTER[1])
    x1, x2 = int(w * qc.COLOR_CENTER[0]), int(w * qc.COLOR_CENTER[1])
    crop = img_bgr[y1:y2, x1:x2]
    b, g, r = _channels(crop)
    chroma = np.maximum(np.maximum(abs(r - g), abs(g - b)), abs(r - b))
    raw_mask = (chroma > CHROMA)
    ui_mask = _cool_ui_mask(raw_mask, b, r)          # 青色界面笔画不计入彩色占比
    color_mask = raw_mask & ~ui_mask
    n_color = int(color_mask.sum())
    color_frac = n_color / max(chroma.size, 1)
    largest_area, largest_center = 0, None
    if n_color:
        n, _, stats, centroids = cv2.connectedComponentsWithStats(
            color_mask.astype(np.uint8))
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] > largest_area:
                largest_area = int(stats[k, cv2.CC_STAT_AREA])
                largest_center = [int(round(centroids[k][0] + x1)),
                                  int(round(centroids[k][1] + y1))]   # 还原全坐标
    warm = color_mask & ((r - b) > WARM_MARGIN)
    warm_frac = int(warm.sum()) / n_color if n_color else 0.0
    if color_frac >= COLOR_FRAC_EXCLUDE and warm_frac >= WARM_FRAC_EXCLUDE:
        status = "exclude_color"   # 暖色血流区优先判排除（只写报告，不删原图）
    elif color_frac >= COLOR_FRAC_REVIEW:
        status = "needs_review"     # 不确定的暖色/彩色图：不进入后续自动分割
    else:
        status = "pass"
    return {"color_frac": round(color_frac, 6), "n_color_px": n_color,
            "n_cool_ui_px": int(ui_mask.sum()),
            "largest_blob_area": largest_area, "largest_blob_center": largest_center,
            "warm_frac": round(warm_frac, 4), "status": status}


def _warm_mask(img_bgr: np.ndarray) -> np.ndarray:
    """暖色像素 mask（彩色且 R-B>15）；青色与黑白不算。"""
    if img_bgr.ndim == 2:
        return np.zeros(img_bgr.shape, bool)
    b, g, r = _channels(img_bgr)
    chroma = np.maximum(np.maximum(abs(r - g), abs(g - b)), abs(r - b))
    return (chroma > CHROMA) & ((r - b) > WARM_MARGIN)


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# 孪生判据：稀疏差分
# ---------------------------------------------------------------------------

def sparse_diff_stats(a_gray: np.ndarray, b_gray: np.ndarray) -> dict:
    """孪生判据的差分统计：中心区差值中位数、p90，全图差 >12 像素占比。

    孪生判据（AGENTS.md 2026-11-20 实测）：中心区中位数与 p90=0、
    frac_gt12 < 0.5%（差分只集中在十字/字母/读数等叠加物）。
    """
    if a_gray.ndim != 2 or b_gray.ndim != 2 or a_gray.shape != b_gray.shape:
        raise ValueError("a_gray/b_gray 必须是同尺寸的二维灰阶图")
    diff = np.abs(a_gray.astype(np.int16) - b_gray.astype(np.int16))
    h, w = diff.shape
    center = diff[int(h * SPARSE_CENTER[0]):int(h * SPARSE_CENTER[1]),
                  int(w * SPARSE_CENTER[0]):int(w * SPARSE_CENTER[1])]
    center = center if center.size else diff
    return {"median": float(np.median(center)),
            "p90": float(np.percentile(center, 90)),
            "frac_gt12": round(float((diff > DIFF_THRESH).mean()), 6)}


# ---------------------------------------------------------------------------
# 召回与配对
# ---------------------------------------------------------------------------

_TS_RE = re.compile(r"(?<!\d)(\d{14})(\d{0,3})(?!\d)")


def parse_timestamp(name: str) -> float | None:
    """从文件名解析拍摄时间（形如 20250106151910294 = YYYYMMDDHHMMSS[mmm]）。

    解析不出返回 None（如 PDF 嵌入件 pdf_xxx_0017.jpg）。
    """
    m = _TS_RE.search(Path(name).stem)
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
    except ValueError:
        return None
    ms = int(m.group(2)) if m.group(2) else 0
    return dt.timestamp() + ms / 1000.0


def _roi_iou(a: list, b: list) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _order_pair(a: Path, b: Path, times, a_img, b_img, roi):
    """初判谁是 measured：时间戳晚者优先；无时间戳时退回"更亮差分像素多的一侧"。

    注意：叠加物在灰度上不一定更亮（实测 P005 的测量帧"变暗像素"约为"变亮"的 2 倍），
    所以这只是初判。folder_pipeline 在差分标记出来后会用两侧十字臂对比度复核
    （`cross_side_strengths`）：无时间戳的对按它改判，有时间戳但方向相反的转人工。
    """
    ta, tb = times.get(a), times.get(b)
    if ta is not None and tb is not None:
        return (a, b) if ta >= tb else (b, a), "timestamp"
    x1, y1, x2, y2 = roi
    ga = _gray(a_img[y1:y2, x1:x2]).astype(np.int16)
    gb = _gray(b_img[y1:y2, x1:x2]).astype(np.int16)
    pick = (a, b) if int(((ga - gb) > DIFF_THRESH).sum()) >= int(((gb - ga) > DIFF_THRESH).sum()) else (b, a)
    return pick, "diff_brightness"


def find_twin_pairs(image_paths, *, imgs=None, rois=None, rejected=None) -> list[dict]:
    """在候选图里找孪生帧对（规则文档 §3 C）。

    召回 = 同尺寸 + 文件名时间戳 |Δt| ≤ 60s；任一侧解析不出时间戳则同尺寸全配
    （用于逮住 PDF 嵌入件副本这类无时间戳的同图副本）。相关系数不参与判定。
    每张先 suggest_roi；两图 ROI 交集占比 < 0.5（构图不同）则跳过该对，
    否则取 ROI 交集对齐坐标后做稀疏差分：
    - frac_gt12 == 0                    → "duplicate"（同一张图的两份副本，绝不算孪生）
    - 0 < frac_gt12 < 0.005 且 median/p90 == 0 → "paired"（measured = 时间晚者）
    - 一对多/多对一                      → "ambiguous"
    其余候选对不进结果；若调用方传入 rejected(list)，差异占比 < NEAR_MISS_FRAC_MAX
    的"差一点"候选对与时间邻近但构图不同的对会记在里面（只报告，永不自动配对）。

    imgs / rois（{Path: 数组 / [x1,y1,x2,y2]}）可由调用方传入，避免重复读图和
    重复 suggest_roi（单帧约 6 秒）；缺失的项仍在本函数内补算。
    """
    paths = []
    for p in image_paths:
        p = Path(p)
        if p not in paths:
            paths.append(p)
    given_imgs = dict(imgs or {})
    given_rois = dict(rois or {})
    imgs, times, rois = {}, {}, {}
    for p in paths:
        img = given_imgs.get(p)
        if img is None:
            img = review_imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        imgs[p] = img
        times[p] = parse_timestamp(p.name)
        roi0 = given_rois.get(p)
        rois[p] = list(roi0) if roi0 is not None else suggest_roi(img).get("roi")

    items = list(imgs)
    candidates = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if imgs[a].shape[:2] != imgs[b].shape[:2]:
                continue
            ta, tb = times[a], times[b]
            if ta is not None and tb is not None and abs(ta - tb) > TWIN_DT_MAX:
                continue
            candidates.append((a, b))

    prelim = []
    for a, b in candidates:
        ra, rb = rois[a], rois[b]
        if ra is None or rb is None:
            continue
        if ra == rb:
            roi = ra
        elif _roi_iou(ra, rb) >= ROI_IOU_MIN:
            # 孪生帧上的十字/字母会把 suggest_roi 的收紧边界平移几十像素
            # （实测 P005 四对 IoU 均 0.85）；构图一致 → 取交集对齐两图坐标。
            roi = [max(ra[0], rb[0]), max(ra[1], rb[1]),
                   min(ra[2], rb[2]), min(ra[3], rb[3])]
        else:
            if rejected is not None and times[a] is not None and times[b] is not None:
                rejected.append({"image_a": str(a), "image_b": str(b),
                                 "reason": "roi_mismatch",
                                 "roi_iou": round(_roi_iou(ra, rb), 3)})
            continue                      # 两图超声有效区构图不同 → 跳过该对
        stats = sparse_diff_stats(_gray(imgs[a])[roi[1]:roi[3], roi[0]:roi[2]],
                                  _gray(imgs[b])[roi[1]:roi[3], roi[0]:roi[2]])
        frac = stats["frac_gt12"]
        if frac == 0:
            st = "duplicate"
        elif (frac < SPARSE_FRAC_MAX and stats["median"] == 0
              and stats["p90"] == 0):
            st = "paired"
        else:
            if rejected is not None and frac < NEAR_MISS_FRAC_MAX:
                rejected.append({"image_a": str(a), "image_b": str(b),
                                 "reason": "not_sparse_enough",
                                 "frac_gt12": frac, "median": stats["median"],
                                 "p90": stats["p90"], "roi": [int(v) for v in roi]})
            continue
        prelim.append({"a": a, "b": b, "st": st, "stats": stats, "roi": [int(v) for v in roi]})

    partner: Counter = Counter()
    for e in prelim:
        if e["st"] == "paired":
            partner[e["a"]] += 1
            partner[e["b"]] += 1

    entries = []
    for e in prelim:
        a, b, st = e["a"], e["b"], e["st"]
        status = st
        if st == "paired" and (partner[a] > 1 or partner[b] > 1):
            status = "ambiguous"          # 一对多/多对一，禁止取最高分自动通过
        (measured, clean), order_basis = _order_pair(a, b, times, imgs[a], imgs[b], e["roi"])
        dt = None
        if times[a] is not None and times[b] is not None:
            dt = round(abs(times[a] - times[b]), 3)
        entries.append({
            "image_a": str(a), "image_b": str(b),
            "measured": str(measured) if st != "duplicate" else None,
            "clean_twin": str(clean) if st != "duplicate" else None,
            "status": status, "dt_s": dt,
            "order_basis": order_basis, "order_conflict": False,
            "diff": e["stats"], "roi": [int(v) for v in e["roi"]],
        })
    return entries


# ---------------------------------------------------------------------------
# 差分标记 = 医生提示候选（规则文档 §3 D）
# ---------------------------------------------------------------------------

def _block_gap(a, b) -> int:
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return max(dx, dy)


def _cluster_blocks(blocks, gap, max_extent=MAX_MARK_EXTENT):
    """把邻近的差分小块聚成标记（中心断开的 × 是多个 ~9×9 小块）。

    贪心凝聚：每轮合并间距最小的一对，但合并后外接框任一边不得超过
    max_extent。只靠间距会把十字与紧贴的字母标签聚成一个（实测 P004 间隙
    约 3 像素，合并后 31×14，中心被拉偏 8–12 像素）；真十字（含断开的 ×）
    外接框实测 ≤24 像素，合并上限就是这个尺寸约束。

    blocks: [(x1, y1, x2, y2, area)]，ROI 坐标。
    """
    clusters = [{"bb": list(b[:4]), "blocks": [b]} for b in blocks]
    while True:
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                g = _block_gap(clusters[i]["bb"], clusters[j]["bb"])
                if g > gap or (best is not None and g >= best[0]):
                    continue
                a, b = clusters[i]["bb"], clusters[j]["bb"]
                merged = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                if merged[2] - merged[0] > max_extent or merged[3] - merged[1] > max_extent:
                    continue
                best = (g, i, j, merged)
        if best is None:
            return [c["blocks"] for c in clusters]
        _, i, j, merged = best
        clusters[i] = {"bb": merged, "blocks": clusters[i]["blocks"] + clusters[j]["blocks"]}
        clusters.pop(j)


def _classify_cluster(bbox, roi_shape):
    """按块面积/位置/形状区分十字、旁侧字母与读数文字（启发式，未经真值验证）。

    bbox 为 ROI 坐标下的标记外接框；对称性检验在调用方做。
    """
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    aspect = w / h if h else float("inf")
    rh, rw = roi_shape[:2]
    if aspect > TEXT_ASPECT or 1 / aspect > TEXT_ASPECT or max(w, h) > CROSS_MAX_SIDE:
        return "text"                     # 细长条/大块 → 读数文字行
    if cy > rh * (1 - BOTTOM_TEXT_FRAC):
        return "text"                     # ROI 底部 → 读数栏文字
    if x1 <= EDGE_TEXT_PX or x2 >= rw - EDGE_TEXT_PX:
        return "text"                     # 贴 ROI 左/右边缘 → 侧边深度标尺/界面元素
    if not (CROSS_MIN_SIDE <= w <= CROSS_MAX_SIDE and CROSS_MIN_SIDE <= h <= CROSS_MAX_SIDE
            and CROSS_ASPECT[0] <= aspect <= CROSS_ASPECT[1]):
        return "unknown"
    return "cross"


def _cluster_symmetry(diff_mask, bbox) -> float:
    """标记块膨胀后绕外接框中心 180° 旋转的自对称比例：十字（含中心断开、
    JPEG 碎片）高；字母/文字低。膨胀用于合并反锯齿碎片，不改变几何形状。"""
    x1, y1, x2, y2 = bbox
    patch = diff_mask[y1:y2, x1:x2]
    total = int(patch.sum())
    if total == 0:
        return 0.0
    d = cv2.dilate(patch, np.ones((SYMMETRY_DILATE, SYMMETRY_DILATE), np.uint8))
    rot = d[::-1, ::-1]
    return int((d & rot).sum()) / int(d.sum())


def _marker_strength(ga: np.ndarray, gb: np.ndarray, x: int, y: int) -> float:
    """候选中心附近的最强十字臂对比度（x/+ 两种样式取大，两张图取大）。

    叠加物只在测量帧里，孪生干净帧上近 0，取两张图的最大值即无需知道谁是测量帧。
    """
    best = 0.0
    for g in (ga, gb):
        for xx in range(x - STRENGTH_SEARCH_PX, x + STRENGTH_SEARCH_PX + 1):
            for yy in range(y - STRENGTH_SEARCH_PX, y + STRENGTH_SEARCH_PX + 1):
                if 0 <= xx < g.shape[1] and 0 <= yy < g.shape[0]:
                    best = max(best, _arm_contrast(g, xx, yy, STRENGTH_RADIUS, True),
                               _arm_contrast(g, xx, yy, STRENGTH_RADIUS, False))
    return float(best)


def diff_marks(a_bgr: np.ndarray, b_bgr: np.ndarray, roi) -> list[dict]:
    """两孪生图在 ROI 子图上的差分标记（规则文档 §3 D）。

    |ga-gb|>12 的连通块聚成标记（中心断开的 × 聚成一个）；按块面积/位置/
    对称性剔除旁侧字母与读数文字。每个标记：
    {"center": (x, y)（已加回 ROI 偏移、原图全坐标）, "blocks": [...], "kind":
     "cross"|"text"|"unknown"}。
    差分得到的是标记候选，不是独立真值。
    """
    if a_bgr.shape[:2] != b_bgr.shape[:2]:
        raise ValueError("两图尺寸不一致，先在召回阶段过滤")
    x1, y1, x2, y2 = (int(v) for v in roi)
    ga = _gray(a_bgr[y1:y2, x1:x2])
    gb = _gray(b_bgr[y1:y2, x1:x2])
    diff = np.abs(ga.astype(np.int16) - gb.astype(np.int16)) > DIFF_THRESH
    diff = diff.astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(diff)
    blocks = []
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < MIN_BLOCK_AREA:
            continue
        bx1 = int(stats[k, cv2.CC_STAT_LEFT])
        by1 = int(stats[k, cv2.CC_STAT_TOP])
        bw = int(stats[k, cv2.CC_STAT_WIDTH])
        bh = int(stats[k, cv2.CC_STAT_HEIGHT])
        blocks.append((bx1, by1, bx1 + bw, by1 + bh, area))
    if not blocks:
        return []

    clusters = _cluster_blocks(blocks, MARK_CLUSTER_GAP)
    info = []
    for cluster in clusters:
        bx1 = min(b[0] for b in cluster)
        by1 = min(b[1] for b in cluster)
        bx2 = max(b[2] for b in cluster)
        by2 = max(b[3] for b in cluster)
        area = sum(b[4] for b in cluster)
        sym = _cluster_symmetry(diff, (bx1, by1, bx2, by2))
        info.append({"bbox": (bx1, by1, bx2, by2), "area": area,
                     "symmetry": round(sym, 3), "cluster": cluster, "kind": "unknown"})

    # 第一遍：形状/位置初分类；十字候选需通过膨胀后 180° 对称性检验（字母翻转不对称）
    for it in info:
        it["kind"] = _classify_cluster(it["bbox"], diff.shape)
        if it["kind"] == "cross" and it["symmetry"] < CROSS_SYMMETRY_MIN:
            it["kind"] = "unknown"
    # 第一遍半：紧贴的两个十字候选 = 一个十字 + 它旁边的字母标签。字母块可比十字
    # 大（P004 实测）也可更小，不能按面积判；改用十字臂对比度（臂上亮、臂间暗），
    # 同一相邻组里取最强者为十字。一组 ≥3 个无法判断 → unknown（转人工）。
    ga_full, gb_full = _gray(a_bgr), _gray(b_bgr)
    near_cross = [it for it in info if it["kind"] == "cross"]
    for it in near_cross:
        it["center_roi"] = ((it["bbox"][0] + it["bbox"][2]) / 2,
                            (it["bbox"][1] + it["bbox"][3]) / 2)
    seen = set()
    for i, it in enumerate(near_cross):
        if i in seen:
            continue
        group, stack = [], [i]
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            group.append(k)
            for m in range(len(near_cross)):
                if m not in seen and math.dist(near_cross[k]["center_roi"],
                                               near_cross[m]["center_roi"]) <= LETTER_PAIR_PX:
                    stack.append(m)
        if len(group) == 1:
            continue
        if len(group) > 2:
            for k in group:
                near_cross[k]["kind"] = "unknown"
            continue
        for k in group:
            c = near_cross[k]["center_roi"]
            near_cross[k]["strength"] = _marker_strength(
                ga_full, gb_full, int(round(c[0])) + x1, int(round(c[1])) + y1)
        keep = max(group, key=lambda k: near_cross[k]["strength"])
        for k in group:
            if k != keep:
                near_cross[k]["kind"] = "text"
                near_cross[k]["letter_rule"] = "arm_contrast"
    # 第二遍：旁侧字母/碎块——小块落在更大的十字附近 → text（字母与十字同色，
    # 不能只按颜色/形状区分；按大小与相对位置剔除，规则文档 D 步）
    cross_info = [it for it in info if it["kind"] == "cross"]
    for it in info:
        if it["kind"] == "text":
            continue
        bw = it["bbox"][2] - it["bbox"][0]
        bh = it["bbox"][3] - it["bbox"][1]
        cx = (it["bbox"][0] + it["bbox"][2]) / 2
        cy = (it["bbox"][1] + it["bbox"][3]) / 2
        near_bigger = any(
            abs(cx - (c["bbox"][0] + c["bbox"][2]) / 2) <= LETTER_NEAR_PX
            and abs(cy - (c["bbox"][1] + c["bbox"][3]) / 2) <= LETTER_NEAR_PX
            and c is not it and c["area"] >= 1.5 * it["area"]
            for c in cross_info)
        is_small = max(bw, bh) <= LETTER_MAX_SIDE and it["area"] <= LETTER_MAX_AREA
        if near_bigger and (is_small or it["kind"] == "unknown"):
            it["kind"] = "text"

    marks = []
    for it in sorted(info, key=lambda t: (t["bbox"][1], t["bbox"][0])):
        bx1, by1, bx2, by2 = it["bbox"]
        marks.append({
            "center": (int(round((bx1 + bx2) / 2)) + x1,      # 加回 ROI 偏移 → 原图全坐标
                       int(round((by1 + by2) / 2)) + y1),
            "blocks": [{"bbox": [b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1], "area": b[4]}
                       for b in it["cluster"]],
            "kind": it["kind"], "area": it["area"], "symmetry": it["symmetry"],
            "letter_rule": it.get("letter_rule"), "strength": it.get("strength"),
        })
    return marks


def flag_repeated_marks(marks_per_pair: list[list[dict]],
                        tol: float = UI_REPEAT_TOL_PX,
                        min_pairs: int = UI_REPEAT_MIN_PAIRS) -> list[dict]:
    """同一文件夹内，中心坐标在 tol 像素内重复出现于 ≥min_pairs 个不同配对的
    cross/unknown 标记 → 固定位置的界面元素（真十字不会在每次测量里落同一点）。

    就地把这些标记的 kind 改为 "ui_repeat"（不再计入十字/未知），并返回
    [{"center", "n_pairs"}] 供报告留痕。只有 1 个配对时无从判断，原样放行。
    先全部判定再统一改写，避免改写顺序影响结果。
    """
    flagged = []
    for i, marks in enumerate(marks_per_pair):
        for m in marks:
            if m["kind"] not in ("cross", "unknown"):
                continue
            hit = {i}
            for j, other in enumerate(marks_per_pair):
                if j == i:
                    continue
                if any(o["kind"] in ("cross", "unknown")
                       and math.hypot(o["center"][0] - m["center"][0],
                                      o["center"][1] - m["center"][1]) <= tol
                       for o in other):
                    hit.add(j)
            if len(hit) >= min_pairs:
                flagged.append((m, len(hit)))
    out = []
    for m, n in flagged:
        m["kind"] = "ui_repeat"
        out.append({"center": list(m["center"]), "n_pairs": n})
    return out


# ---------------------------------------------------------------------------
# 双保险：配对后的色度复核（规则文档 §3 A 末段）
# ---------------------------------------------------------------------------

def _warm_blob_hit(warm_mask: np.ndarray, min_area: int | None = None) -> tuple[bool, int, list]:
    """暖色 mask 里是否存在"像血流斑块"的连通块：面积够大、不是细长文字、
    不贴 ROI 边缘。

    界面橙色 logo/文字不能拿来排除整对孪生（实测 P004 底部 33×10 横条与
    20×31 竖条都落在 ROI 底部 ~92% 高度的读数/界面带，上半截会跨过底部带
    边界）；返回 (是否命中, 最大块面积, 全部块描述)。
    """
    mask = warm_mask.astype(np.uint8)
    mh, mw = mask.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    hit, best, blobs = False, 0, []
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < 20:
            continue
        bx = int(stats[k, cv2.CC_STAT_LEFT])
        by = int(stats[k, cv2.CC_STAT_TOP])
        bw = int(stats[k, cv2.CC_STAT_WIDTH])
        bh = int(stats[k, cv2.CC_STAT_HEIGHT])
        thin = (bw / max(bh, 1) > GUARD_THIN_ASPECT or bh / max(bw, 1) > GUARD_THIN_ASPECT) \
            and min(bw, bh) <= GUARD_THIN_MIN_SIDE
        at_edge = (by + bh) >= mh * (1 - GUARD_EDGE_FRAC) \
            or bx <= GUARD_EDGE_PX or (bx + bw) >= mw - GUARD_EDGE_PX
        entry = {"area": area, "bbox": [bw, bh], "thin": thin, "at_edge": at_edge}
        blobs.append(entry)
        if thin or at_edge:
            continue          # 细长文字/贴边界面元素：不算血流证据
        best = max(best, area)
        if area >= (min_area if min_area is not None else GUARD_WARM_BLOB_MIN):
            hit = True
    return hit, best, blobs


def pair_color_guard(a_bgr: np.ndarray, b_bgr: np.ndarray, roi) -> dict:
    """双保险：配对后再对两图 ROI 与差分区域各查一次色度，任一命中暖色即判排除。

    两张同为彩色孪生时差分只剩十字、稀疏判据会通过；小范围血流也可能低于
    入口面积阈值——这两种情况只能靠配对后的色度复核挡住。判据是暖色连通块
    （紧实、面积 ≥ GUARD_WARM_BLOB_MIN），细长橙色界面文字/logo 不算命中。
    """
    x1, y1, x2, y2 = (int(v) for v in roi)
    ca = a_bgr[y1:y2, x1:x2]
    cb = b_bgr[y1:y2, x1:x2]
    sa, sb = color_screen(ca), color_screen(cb)
    wa = int(_warm_mask(ca).sum())
    wb = int(_warm_mask(cb).sum())
    hit_a, best_a, blobs_a = _warm_blob_hit(_warm_mask(ca))
    hit_b, best_b, blobs_b = _warm_blob_hit(_warm_mask(cb))
    ga = _gray(ca).astype(np.int16)
    gb = _gray(cb).astype(np.int16)
    diff_region = cv2.dilate(
        (np.abs(ga - gb) > DIFF_THRESH).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # 差分区域暖色：只数"像血流"的块（非细长、不贴边），两帧间会闪烁/变化的
    # 界面元素（如底部橙色 logo 只在其中一帧出现）不算血流证据。
    _, _, diff_blobs_a = _warm_blob_hit(_warm_mask(ca) & diff_region, GUARD_DIFF_WARM_MIN_PX)
    _, _, diff_blobs_b = _warm_blob_hit(_warm_mask(cb) & diff_region, GUARD_DIFF_WARM_MIN_PX)
    dwa = sum(b["area"] for b in diff_blobs_a if not b["thin"] and not b["at_edge"])
    dwb = sum(b["area"] for b in diff_blobs_b if not b["thin"] and not b["at_edge"])
    reasons = []
    if sa["status"] == "exclude_color" or sb["status"] == "exclude_color":
        reasons.append("roi_color_screen")
    if hit_a or hit_b:
        reasons.append("roi_warm_blob")
    if max(dwa, dwb) >= GUARD_DIFF_WARM_MIN_PX:
        reasons.append("diff_region_warm")
    return {"status": "exclude_color" if reasons else "pass",
            "reasons": reasons,
            "roi_screens": [sa, sb],
            "warm_px": [wa, wb], "warm_blob_max_area": [best_a, best_b],
            "warm_blobs": [blobs_a, blobs_b], "diff_warm_px": [dwa, dwb]}


def cross_side_strengths(a_bgr: np.ndarray, b_bgr: np.ndarray, marks: list[dict]) -> tuple[float, float]:
    """两张图在已检出十字中心处的平均十字臂对比度 (a 侧, b 侧)。

    测量帧上十字臂明显高于背景；干净孪生帧同一位置只有组织纹理。用它判断
    "哪张带十字"，不依赖叠加物比背景亮还是暗（灰度方向在真实数据上不可靠）。
    """
    crosses = [m for m in marks if m["kind"] == "cross"]
    if not crosses:
        return 0.0, 0.0
    ga, gb = _gray(a_bgr), _gray(b_bgr)
    out = []
    for g in (ga, gb):
        vals = []
        for m in crosses:
            x, y = int(round(m["center"][0])), int(round(m["center"][1]))
            best = 0.0
            for xx in range(x - STRENGTH_SEARCH_PX, x + STRENGTH_SEARCH_PX + 1):
                for yy in range(y - STRENGTH_SEARCH_PX, y + STRENGTH_SEARCH_PX + 1):
                    if 0 <= xx < g.shape[1] and 0 <= yy < g.shape[0]:
                        best = max(best, _arm_contrast(g, xx, yy, STRENGTH_RADIUS, True),
                                   _arm_contrast(g, xx, yy, STRENGTH_RADIUS, False))
            vals.append(best)
        out.append(float(np.mean(vals)))
    return out[0], out[1]


def _cross2(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def crossing_lines_pairing(centers) -> dict:
    """四点能否拆成两条相交的线段（两条测量径交叉，端点不必成矩形）。

    真实测量是两条径线，端点围成的是任意凸四边形，不是矩形/平行四边形
    （P004 `150734474→150739983` 就是：suggest_groups 的矩形判据不过，但两条径明显相交）。
    交点参数需落在两线段内部（0.05~0.95），排除共线/端点相接。
    """
    pts = [tuple(float(v) for v in c) for c in centers]
    if len(pts) != 4 or len(set(pts)) != 4:
        return {"ok": False, "pairing": None}
    found = []
    for pairing in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        (i, j), (k, l) = pairing
        p, r = np.array(pts[i]), np.array(pts[j]) - np.array(pts[i])
        q, s_ = np.array(pts[k]), np.array(pts[l]) - np.array(pts[k])
        den = _cross2(r, s_)
        if abs(den) < 1e-9:
            continue
        t = _cross2(q - p, s_) / den
        u = _cross2(q - p, r) / den
        if 0.05 <= t <= 0.95 and 0.05 <= u <= 0.95:
            found.append(pairing)
    return {"ok": len(found) == 1, "pairing": found[0] if len(found) == 1 else None}
