"""带符号的边界位移：人把 AI 的轮廓往外扩了还是往里缩了、扩缩了多少像素。

账本里的 px_changed / iou 只说"改了多少"，不说方向；area_ratio 把一帧所有病灶合在一起，
一个外扩一个内缩会互相抵消。这里按病灶逐个配对，给出有方向的数：
  正 = 人的轮廓在 AI 轮廓外侧（向外扩），负 = 向内缩。

定义（平均法向位移，梯形法则）：
    displacement_px = (人的面积 − AI 的面积) / ((人的周长 + AI 的周长) / 2)
对圆形均匀外扩 d 像素，结果严格等于 d；不依赖逐像素采样，没有半像素的离散化偏差。
displacement_rel = displacement_px / AI 的等效半径(√(A/π))，无量纲，用于不同大小/分辨率之间比较。
纯函数，不碰磁盘。
"""
import math

import cv2
import numpy as np

from .labelme_io import shape_polygon

# 人改后的多边形与 AI 多边形重叠度低于此值，视为"删了旧的 + 画了新的"，不算同一病灶的修正。
MIN_MATCH_IOU = 0.2


def _raster(poly, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
    return m


def _area_perimeter(poly) -> tuple[float, float]:
    pts = np.array(poly, np.float32)
    return float(abs(cv2.contourArea(pts))), float(cv2.arcLength(pts, True))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return int((a & b).sum()) / union if union else 0.0


def _items(doc: dict) -> tuple[list[dict], int]:
    """doc → [{label, poly}]（只取面状 shape）与被跳过的非面状 shape 个数。"""
    out, skipped = [], 0
    for s in doc.get("shapes", []) or []:
        poly = shape_polygon(s)
        if poly is None:
            skipped += 1
        else:
            out.append({"label": s.get("label"), "poly": poly})
    return out, skipped


def _match(before: list[dict], after: list[dict], h: int, w: int) -> list[tuple[int, int, float]]:
    """按 IoU 从高到低贪心配对，一对一。返回 [(before下标, after下标, iou)]。"""
    ma = [_raster(x["poly"], h, w) for x in before]
    mb = [_raster(x["poly"], h, w) for x in after]
    cands = sorted(((_iou(a, b), i, j) for i, a in enumerate(ma) for j, b in enumerate(mb)),
                   reverse=True)
    used_a, used_b, pairs = set(), set(), []
    for iou, i, j in cands:
        if iou < MIN_MATCH_IOU:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j, iou))
    return pairs


def displacement(ai_poly, human_poly) -> tuple[float | None, float | None, float, float]:
    """单个病灶的 (displacement_px, displacement_rel, area_ai, area_human)。AI 面积为 0 时位移为 None。"""
    a_ai, p_ai = _area_perimeter(ai_poly)
    a_h, p_h = _area_perimeter(human_poly)
    mean_perim = (p_ai + p_h) / 2
    if a_ai <= 0 or mean_perim <= 0:
        return None, None, a_ai, a_h
    d = (a_h - a_ai) / mean_perim
    r_eq = math.sqrt(a_ai / math.pi)
    return d, d / r_eq, a_ai, a_h


def compare_docs(before: dict, after: dict) -> dict:
    """比较"AI 原稿"与"人改后"两份 labelme 文档，逐病灶给出带符号的边界位移。

    返回：
      lesions：每个病灶一项 {status: matched|deleted|added, label_before, label_after,
               iou, displacement_px, displacement_rel, area_ai, area_human}
      displacement_px / displacement_rel：所有 matched 病灶的简单平均（没有可比病灶则为 None）
      n_matched / n_added / n_deleted / n_skipped_shapes
    """
    h = int(before.get("imageHeight") or after.get("imageHeight"))
    w = int(before.get("imageWidth") or after.get("imageWidth"))
    b_items, sk_b = _items(before)
    a_items, sk_a = _items(after)
    pairs = _match(b_items, a_items, h, w)
    matched_b = {i for i, _, _ in pairs}
    matched_a = {j for _, j, _ in pairs}

    lesions = []
    for i, j, iou in sorted(pairs):
        d, rel, a_ai, a_h = displacement(b_items[i]["poly"], a_items[j]["poly"])
        lesions.append({"status": "matched", "label_before": b_items[i]["label"],
                        "label_after": a_items[j]["label"], "iou": round(iou, 4),
                        "displacement_px": None if d is None else round(d, 3),
                        "displacement_rel": None if rel is None else round(rel, 4),
                        "area_ai": round(a_ai, 1), "area_human": round(a_h, 1)})
    for i, it in enumerate(b_items):
        if i not in matched_b:
            lesions.append({"status": "deleted", "label_before": it["label"], "label_after": None,
                            "iou": 0.0, "displacement_px": None, "displacement_rel": None,
                            "area_ai": round(_area_perimeter(it["poly"])[0], 1), "area_human": 0.0})
    for j, it in enumerate(a_items):
        if j not in matched_a:
            lesions.append({"status": "added", "label_before": None, "label_after": it["label"],
                            "iou": 0.0, "displacement_px": None, "displacement_rel": None,
                            "area_ai": 0.0, "area_human": round(_area_perimeter(it["poly"])[0], 1)})

    ds = [x["displacement_px"] for x in lesions if x["displacement_px"] is not None]
    rs = [x["displacement_rel"] for x in lesions if x["displacement_rel"] is not None]
    return {
        "lesions": lesions,
        "displacement_px": round(sum(ds) / len(ds), 3) if ds else None,
        "displacement_rel": round(sum(rs) / len(rs), 4) if rs else None,
        "n_matched": len(pairs),
        "n_added": len(a_items) - len(matched_a),
        "n_deleted": len(b_items) - len(matched_b),
        "n_skipped_shapes": sk_b + sk_a,
    }
