"""路线 B：参照帧病灶模板检索——把"哪几帧含病灶"变成排序问题。

用户拍板（2026-10-30）：无提示帧用参照帧的病灶 patch 做模板匹配检索，
人从高相似度往低翻，跳过明确低分段（排序辅助，非硬阈值二分——失败
安全：误排的代价是多翻几帧，不会漏标）。

实测（P001，2026-10-30）：主肿物段 09:27（8 帧）平均 0.541，其他段
0.32~0.38；阈值 0.42 时 4/7 命中、54 帧 0 误召。

关键认知：
- 同一分钟 = 同一扫查目标（文件名时间戳 HHMM 在第 9-12 位），
  "分钟段"比"帧"更实用的检索单元；
- 参照帧原件与 ref/ref_01 是同一张图（分数恒 1.0），结果要标注剔除；
- 淋巴结/钙化簇与主肿物模板不相似是正确行为（按规范它们也不标）。

模板来源：MedSAM2 掩膜的包围盒 + 边距（掩膜没有时可直接传 bbox）。
"""
from pathlib import Path

import cv2
import numpy as np
from .review_image_io import imread as review_imread, imwrite as review_imwrite

# --- 可调参数（P001 实测标定）---
SCALES = (0.5, 0.65, 0.8, 1.0, 1.2)  # 病灶在 不同帧的尺度变化范围
PAD = 15          # 模板边距（px）：带一点周围组织做上下文
DEFAULT_TOP_K = 12  # 默认返回的高分段帧数
# 与模板同一张图（参照帧原件在 jpg 文件夹里也有一份，分数≈0.99）。
# 不自动识别的话，它会霸占第一名并让"段分数"虚高（P006 曾因此误判成"各模板锁定各自段"）。
SAME_IMAGE_SCORE = 0.97
# 区分度：非参照帧"最高分−中位数"。P001 0.24、P005 0.32 有明显高分段，P006 仅 0.03~0.08 近乎平坦。
# 0.15 夹在两类之间，**只来自 3 个患者，是经验值不是统计检验**；低于它只说明"排序没有参考价值"。
DISTINCT_GAP = 0.15


def _timestamp_minute(name: str) -> str:
    """文件名 → 'HH:MM'（同一分钟=同一扫查目标的启发式）。"""
    import re
    m = re.match(r"\d{8}(\d{2})(\d{2})\d+", Path(name).name)
    return f"{m.group(1)}:{m.group(2)}" if m else ""


def build_template(ref_image: str | Path, mask_path: str | Path | None = None,
                   box: tuple | None = None) -> np.ndarray:
    """从参照帧提取病灶模板（灰度 patch）。

    优先级：mask（MedSAM2 掩膜，取包围盒）> box（caliper 框）。
    返回灰度图；失败抛 ValueError。
    """
    ref = review_imread(str(ref_image), cv2.IMREAD_GRAYSCALE)
    if ref is None:
        raise FileNotFoundError(f"读参照帧失败: {ref_image}")
    h, w = ref.shape
    if mask_path is not None:
        mask = review_imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"读掩膜失败: {mask_path}")
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            raise ValueError("掩膜为空，无法建模板")
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    elif box is not None:
        x1, y1, x2, y2 = (int(v) for v in box)
    else:
        raise ValueError("需要 mask_path 或 box 之一")
    px1, py1 = max(0, x1 - PAD), max(0, y1 - PAD)
    px2, py2 = min(w, x2 + PAD), min(h, y2 + PAD)
    return ref[py1:py2, px1:px2]


def match_score(img: np.ndarray, template: np.ndarray) -> float:
    """多尺度模板匹配单帧得分（TM_CCOEFF_NORMED 最大值）。"""
    best = -1.0
    h, w = img.shape[:2]
    for s in SCALES:
        tw, th = int(template.shape[1] * s), int(template.shape[0] * s)
        if tw > w or th > h or tw < 8 or th < 8:
            continue
        t = cv2.resize(template, (tw, th))
        best = max(best, cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED).max())
    return float(best)


def rank_frames(patient_dir: str | Path, template: np.ndarray,
                ref_names: set[str] | None = None) -> list[dict]:
    """对患者的全部帧按相似度降序排序。

    返回 [{name, score, minute, is_ref}]。is_ref 标注参照帧原件
    （与模板同图，分数恒 ~1.0，确认时应跳过）：名字在 ref_names 里，**或**分数 ≥ SAME_IMAGE_SCORE
    （自动识别，不依赖调用方知道原件叫什么）。极少数静止不动的相邻帧也可能 ≥0.97，
    此时它们只是不参与排序统计，仍在返回里，不会被丢弃。
    """
    d = Path(patient_dir)
    imgs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
    if ref_names is None:
        ref_names = set()
    rows = []
    for p in imgs:
        img = review_imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        score = round(match_score(img, template), 4)
        rows.append({
            "name": p.name,
            "score": score,
            "minute": _timestamp_minute(p.name),
            "is_ref": p.name in ref_names or score >= SAME_IMAGE_SCORE,
        })
    rows.sort(key=lambda r: -r["score"])
    return rows


def rank_report(rows: list[dict], top_k: int = DEFAULT_TOP_K) -> dict:
    """排序结果 → 汇总（高分段 + 分钟段聚合）。"""
    non_ref = [r for r in rows if not r["is_ref"]]
    scores = [r["score"] for r in non_ref]
    # 分钟段聚合：段的分数 = 段内最高分
    seg = {}
    for r in non_ref:
        seg.setdefault(r["minute"], 0.0)
        seg[r["minute"]] = max(seg[r["minute"]], r["score"])
    seg_sorted = sorted(seg.items(), key=lambda kv: -kv[1])
    median = float(np.median(scores)) if scores else 0.0
    gap = (max(scores) - median) if scores else 0.0
    return {
        "n_frames": len(rows),
        "n_same_as_ref": len(rows) - len(non_ref),
        "top_frames": non_ref[:top_k],
        "minutes": [{"minute": m, "best": round(s, 4)} for m, s in seg_sorted],
        "median": round(median, 4),
        "p95": round(float(np.percentile(scores, 95)), 4) if scores else 0.0,
        "gap": round(gap, 4),
        "distinct": gap >= DISTINCT_GAP,
    }
