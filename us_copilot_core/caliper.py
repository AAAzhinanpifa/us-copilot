"""从超声图像自动检测 caliper 测量十字（×/+），并组装成预标注框。

用户需求（2026-10-30）：框从 PDF 里医生标注的图片自动识别，少量没有标识的
由人确认——定位是"自动提取 + 人工确认"，与项目"AI 预标注 + 人修正"的
架构一致，不追求零确认的完美检测。

算法（2026-10-30 在 P001 参照帧实测 3/3 命中、0 假阳性）：
1. 高阈值(>200)二值化 → 开运算去散点 → 连通域
2. 紧凑小亮团（8~40px、宽高≤10）= 十字中心碎片（十字中心常断成 4 块）
3. 间距≤12px 的碎片聚为一簇，质心即十字中心
4. 过滤：
   - 边缘：x 在 8%~88% 宽度外剔除（界面元素/体标在边缘）
   - 标尺带：y±6 行亮点覆盖率>0.5 且跨度>50% 宽（深度标尺整行横贯）
5. 剩余中心 → 每次测量的十字组 → 取包围盒为 box

已知局限（安全方向失败）：
- 只检"亮十字"，暗十字（黑底标尺区）检不到 → 漏检=人手动给框，不会错标
- 边缘 88% 上限：caliper 真放到 88%+ 位置会漏 → 同上，人工兜底
- 多次测量（多病灶）的十字分组：当前用"全部中心的包围盒"，
  多组测量时需人确认分组（或后续按聚类距离分组）
"""
from pathlib import Path

import cv2
import numpy as np

# --- 可调参数（P001/P005/P006 实测标定）---
BRIGHT_THRESH = 200      # 十字中心亮核阈值
BLOB_AREA = (8, 40)      # 碎片团块面积范围
BLOB_MAX_WH = 10         # 碎片最大宽高
CLUSTER_GAP = 12         # 碎片聚类间距
MIN_FRAGMENTS = 2        # 每簇至少碎片数
X_MARGIN = (0.08, 0.88)  # 有效 x 范围（比例）
Y_TOP_MARGIN = 0.10      # 顶部界面栏排除（比例；Aixplorer 顶部图标实测在 y<10%）
RULER_COVERAGE = 0.3     # 标尺带覆盖率阈值（P001 标尺带实测 0.38，普通行 0.10）
MIN_ARM_SCORE = 1.0      # 十字清晰度：双强臂评分下限（真值实测 1.25~1.44，噪声 <1.0）


def _arm_score(gray, cx, cy) -> float:
    """十字清晰度评分（v3，2026-10-30 七患者实测标定）。

    中心 16x16 窗内统计水平/垂直/两条对角线方向的亮像素覆盖，
    取最强的两个方向：真十字两臂主导（1.25~1.44），纹理噪声/文字
    常为多臂均衡或单臂（<1.0）。不要求中心亮——真实十字中心有暗缝
    （这正是它断裂成 4 块的原因）。
    """
    y0, x0 = cy - 8, cx - 8
    if y0 < 0 or x0 < 0 or y0 + 16 > gray.shape[0] or x0 + 16 > gray.shape[1]:
        return 0.0
    p = (gray[y0:cy + 8, x0:cx + 8] > BRIGHT_THRESH).astype(np.uint8)
    arms = sorted([p[7:9, :].sum() / 2, p[:, 7:9].sum() / 2,
                   sum(p[i, i] for i in range(16)),
                   sum(p[i, 15 - i] for i in range(16))], reverse=True)
    if arms[0] < 8 or arms[1] < 8:
        return 0.0
    return arms[0] / 16 + arms[1] / 16


def detect_cross_centers(gray: np.ndarray) -> list[tuple[int, int]]:
    """检测 caliper 十字中心。返回 [(cx, cy), ...]，未检出返回 []。"""
    _, hi = cv2.threshold(gray, BRIGHT_THRESH, 255, cv2.THRESH_BINARY)
    hi = cv2.morphologyEx(hi, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, stats, centroids = cv2.connectedComponentsWithStats(hi)
    pts = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if BLOB_AREA[0] <= area <= BLOB_AREA[1] and w <= BLOB_MAX_WH and h <= BLOB_MAX_WH:
            pts.append((centroids[i][0], centroids[i][1]))
    if not pts:
        return []
    # 聚类
    clusters = []
    for px, py in pts:
        for c in clusters:
            if any(np.hypot(px - cx, py - cy) <= CLUSTER_GAP for cx, cy in c):
                c.append((px, py))
                break
        else:
            clusters.append([(px, py)])
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if any(np.hypot(a[0] - b[0], a[1] - b[1]) <= CLUSTER_GAP
                       for a in clusters[i] for b in clusters[j]):
                    clusters[i].extend(clusters[j])
                    clusters.pop(j)
                    changed = True
                    break
            if changed:
                break
    w_img = gray.shape[1]
    h_img = gray.shape[0]
    out = []
    for c in clusters:
        if len(c) < MIN_FRAGMENTS:
            continue
        xs = [p[0] for p in c]
        ys = [p[1] for p in c]
        cx, cy = round(sum(xs) / len(c)), round(sum(ys) / len(c))
        if not (X_MARGIN[0] * w_img < cx < X_MARGIN[1] * w_img):
            continue
        # 顶部界面栏排除（Aixplorer 顶部图标实测在 y<10%）
        if cy < Y_TOP_MARGIN * h_img:
            continue
        # 十字清晰度：双强臂主导才算真十字（纹理/文字常为多臂均衡）
        if _arm_score(gray, cx, cy) < MIN_ARM_SCORE:
            continue
        # 标尺带剔除：所在 y±6 行亮点覆盖率高且跨度大
        # （P001 实测：标尺带覆盖率 0.38~0.96，普通行 0.10；阈值取 0.3）
        band = hi[max(0, cy - 6):cy + 7, :]
        cols = np.unique(np.where(band > 0)[1])
        if len(cols) > 50:
            span = cols.max() - cols.min()
            if span > 0.5 * w_img and len(cols) / max(span, 1) > RULER_COVERAGE:
                continue
        out.append((cx, cy))
    return out


def crosses_to_boxes(centers: list[tuple[int, int]]) -> list[tuple[int, int, int, int]]:
    """十字中心 → 预标注框。当前策略：全部中心的包围盒（单次测量场景）。

    多次测量（多病灶）时应按空间聚类分组后各自取包围盒，需人确认分组。
    """
    if not centers:
        return []
    xs = [p[0] for p in centers]
    ys = [p[1] for p in centers]
    return [(min(xs), min(ys), max(xs), max(ys))]


def detect_caliper_box(image_path: str | Path) -> dict:
    """完整入口：图像 → 十字中心 + 候选框。

    返回 {"centers": [...], "boxes": [...], "n": len(centers)}。
    未检出十字时 n=0，调用方应提示人工给框（这正是"少量需要人确认"的设计）。
    """
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"读图失败: {image_path}")
    centers = detect_cross_centers(gray)
    boxes = crosses_to_boxes(centers)
    return {"centers": centers, "boxes": boxes, "n": len(centers)}
