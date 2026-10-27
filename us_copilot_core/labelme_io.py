"""mask / polygon 与 labelme JSON 的互转、存盘（含 AI 原始版备份）。"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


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


def save_annotation(patient_dir: str | Path, image_path: str | Path,
                    polygons: list[list[list[float]]], label: str = "lesion",
                    overwrite: bool = False, ai_baseline: bool = False) -> str:
    """把多边形存成 labelme JSON（与图像同名同目录），返回绝对路径。

    ai_baseline=True 时（AI 预标注路径），首次写入同步备份到 _ai_original/，
    作为后续 recycle diff 的"改前"基线。人用 labelme 保存会覆盖主 JSON，
    备份不动——这正是修正信号的来源。
    """
    img_path = Path(image_path).resolve()
    out = img_path.with_suffix(".json")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} 已存在；确认覆盖请传 overwrite=True")
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"读不到图像: {img_path}")
    h, w = img.shape[:2]
    doc = {
        "version": "5.0.1", "flags": {},
        "shapes": [{"label": label,
                    "points": [[float(x), float(y)] for x, y in p],
                    "shape_type": "polygon", "group_id": None, "flags": {}}
                   for p in polygons],
        "imagePath": img_path.name, "imageData": None,
        "imageHeight": int(h), "imageWidth": int(w),
    }
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    if ai_baseline:
        bak_dir = img_path.parent / "_ai_original"
        if not bak_dir.exists():
            bak_dir.mkdir(exist_ok=True)
        bak = bak_dir / out.name
        if not bak.exists():
            shutil.copy2(out, bak)
    return str(out)


def poly_mask(json_path: str | Path) -> np.ndarray:
    """labelme JSON → 二值掩膜。"""
    j = json.loads(Path(json_path).read_text(encoding="utf-8"))
    m = np.zeros((j["imageHeight"], j["imageWidth"]), np.uint8)
    for s in j.get("shapes", []):
        cv2.fillPoly(m, [np.array(s["points"], np.int32)], 1)
    return m
