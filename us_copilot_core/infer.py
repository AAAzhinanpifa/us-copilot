"""预标注推理。后端可切换：stub（默认，保证链路可跑）↔ medsam2（真模型）。

切换方式：环境变量 US_BACKEND=medsam2（需先完成 models/MedSAM2 安装与权重下载）。
"""
import os
from pathlib import Path

import cv2
import numpy as np

_PRED_DIR = "_predictions"


def get_backend() -> str:
    return os.environ.get("US_BACKEND", "stub")


def predict_masks(ref_image: str, patient_dir: str | Path,
                  targets: list[str] | None = None,
                  session_id: str | None = None,
                  box: tuple | None = None) -> list[dict]:
    """以 ref_image 为参照，对 targets（缺省=全部未标注图）生成预标注。

    返回 [{image, mask_path, score, backend}]；掩膜 PNG 存 _predictions/。
    只回文件路径，不回 base64（上下文经济）。
    medsam2 后端需要 box（caliper 框，原坐标 x1,y1,x2,y2），且实测只对
    单帧做 box prompt 分割——导出关键帧间隔大，视频传播会跟飞（2026-10-21 实测）。
    """
    d = Path(patient_dir)
    preds_dir = d / _PRED_DIR
    if not preds_dir.exists():
        preds_dir.mkdir(exist_ok=True)
    if targets is None:
        imgs = [p for p in sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
                if not p.with_suffix(".json").exists()]
    else:
        imgs = [Path(t) for t in targets]

    backend = get_backend()
    if backend == "medsam2" and box is None:
        raise ValueError("medsam2 后端需要 box（caliper 框，原坐标 x1,y1,x2,y2）")
    results = []
    for img_path in imgs:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        if backend == "medsam2":
            from .medsam2_backend import predict_mask
            mask = predict_mask(str(img_path), box)
        else:
            mask = _stub_mask(w, h)
        mask_path = preds_dir / (img_path.stem + "_mask.png")
        cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))
        results.append({
            "image": str(img_path.resolve()),
            "mask_path": str(mask_path.resolve()),
            "score": round(float(mask.mean()), 4),
            "backend": backend,
        })
    return results


def _stub_mask(w: int, h: int) -> np.ndarray:
    """stub：图像中下部一个椭圆。仅用于链路验证，不是真实分割。"""
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, int(h * 0.55)), (int(w * 0.18), int(h * 0.14)),
                8, 0, 360, 1, -1)
    return m


def uncertainty_regions(mask_path: str, top_k: int = 3) -> list[dict]:
    """区域级不确定性（stub 版）：沿掩膜包围盒切成 top_k 块，按不确定度降序。

    真实版将接入模型的不确定性图（EH-former 思想迁移点）。
    """
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if m is None or m.max() == 0:
        return []
    ys, xs = np.where(m > 0)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    out = []
    for i in range(max(1, min(top_k, 3))):
        xa = x0 + (x1 - x0) * i / top_k
        xb = x0 + (x1 - x0) * (i + 1) / top_k
        out.append({"bbox": [int(xa), y0, int(xb), y1],
                    "p_uncertain": round(0.9 - 0.25 * i, 2),
                    "note": "边界带（stub）"})
    return out
