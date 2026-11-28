"""审查/导出用的标注轮廓后处理（纯函数，不写任何文件）。

处理两类真实问题：
1. 甜甜圈/嵌套：MedSAM2 多候选框时，大轮廓里又套了一个小轮廓（小的是大病灶内部的低回声区），
   两个 shape 的外接框互相包含。修法 = 大轮廓减去内部小区域（布尔差），得到一个带洞的掩膜，
   再回轮廓；若相减后完全空，则整轮廓丢弃。
2. 人工取消误检框：只跳过被 rejected 的候选序号对应的轮廓，不删患者 JSON。

设计：优先返回 mask（处理嵌套时最稳），再可选转回轮廓点。
"""
from __future__ import annotations

import cv2
import numpy as np


def bbox(points) -> tuple[float, float, float, float]:
    a = np.asarray(points, dtype=np.float64)
    return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())


def contains(outer, inner, tol: float = 0.5) -> bool:
    """外接框 outer 是否完全包住 inner。"""
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol
            and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def rasterize(points, shape_hw) -> np.ndarray:
    mask = np.zeros(shape_hw, np.uint8)
    cv2.fillPoly(mask, [np.asarray(points, np.int32).reshape(-1, 1, 2)], 255)
    return mask


def mask_to_polygons(mask: np.ndarray, min_area: float = 60.0) -> list[list[list[float]]]:
    """二值掩膜 → 外轮廓多边形列表（取最大外轮廓；洞的轮廓由 fillPoly 时合并处理）。"""
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) >= min_area:
            out.append([[float(p[0][0]), float(p[0][1])] for p in c])
    return out


def subtract_nested(shapes: list[dict], shape_hw) -> tuple[list[np.ndarray], bool]:
    """返回 (每个 shape 的 mask 列表, 是否发生过嵌套修正)。

    对嵌套：外层 mask 减去被其包住的小轮廓 mask，保留带洞结果；小轮廓若被完全包住则不再单独保留。
    非嵌套：各 shape 独立保留。不修改输入 shapes。
    """
    if not shapes:
        return [], False
    masks = [rasterize(s.get("points") or [], shape_hw) for s in shapes]
    boxes = [bbox(s.get("points") or []) for s in shapes]
    keep = [True] * len(shapes)
    fixed = False
    for i in range(len(shapes)):
        for j in range(len(shapes)):
            if i == j or not keep[j]:
                continue
            if contains(boxes[i], boxes[j]):
                # j 被 i 包住：从 i 中挖掉 j，j 不再单独输出
                area_j = int((masks[j] > 0).sum())
                if area_j == 0:
                    continue
                masks[i] = cv2.subtract(masks[i], masks[j])
                keep[j] = False
                fixed = True
    result = [masks[i] for i in range(len(shapes)) if keep[i] and int((masks[i] > 0).sum()) > 0]
    return result, fixed


def process_shapes(shapes: list[dict], rejected: list[int], shape_hw):
    """综合处理：先按 rejected 序号跳过，再做嵌套挖空。

    返回 (list[shape dict], nested_fixed: bool)。shape dict 含 label/points/shape_type。
    顶点为 numpy 转 float 列表，供下游写 labelme JSON。
    """
    kept = [s for i, s in enumerate(shapes) if i not in set(rejected)]
    if not kept:
        return [], False
    masks, fixed = subtract_nested(kept, shape_hw)
    out = []
    for m in masks:
        polys = mask_to_polygons(m)
        for poly in polys:
            if len(poly) >= 3:
                out.append({"label": "mass", "points": poly,
                            "shape_type": "polygon", "group_id": None, "flags": {}})
    return out, fixed
