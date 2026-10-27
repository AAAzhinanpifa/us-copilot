"""B 轨实测：MedSAM2 在真实患者帧上的 box prompt 分割（单帧 + 相邻帧传播）。

用法： python scripts/test_medsam2_real.py
输出： P001/_predictions/ 下叠加图 ref_01_pred.png / prop_XX_pred.png + 掩膜 png
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from us_copilot_core.medsam2_backend import (
    device_in_use, predict_mask, propagate_masks,
)

P001 = ROOT / "data" / "patients" / "P001"
REF = P001 / "ref" / "ref_01.jpg"
PRED = P001 / "_predictions"
if not PRED.exists():
    PRED.mkdir()

BOX = (290, 160, 800, 500)  # caliper 框（目测：左缘+右缘×、上缘×、下缘×）


def overlay(img_path, mask, out_path):
    img = cv2.imread(str(img_path))
    color = img.copy()
    color[mask > 0] = (0, 0, 255)  # 红色
    out = cv2.addWeighted(img, 0.6, color, 0.4, 0)
    cv2.rectangle(out, BOX[:2], BOX[2:], (0, 255, 0), 2)  # 绿框=box prompt
    cv2.imwrite(str(out_path), out)


def main():
    t0 = time.time()
    mask = predict_mask(REF, BOX)
    t1 = time.time()
    print(f"[单帧] device={device_in_use()}  首跑(含模型加载) {t1-t0:.1f}s  "
          f"掩膜面积占比 {mask.mean():.3f}")
    overlay(REF, mask, PRED / "ref_01_pred.png")
    cv2.imwrite(str(PRED / "ref_01_mask.png"), mask * 255)

    # 二跑：纯推理耗时
    t2 = time.time()
    predict_mask(REF, BOX)
    print(f"[单帧] 二跑(纯推理) {time.time()-t2:.1f}s")

    # 传播：与 ref 时间相邻的 3 帧（按文件名时间戳）
    targets = ["20220620092326256.jpg", "20220620092331371.jpg",
               "20220620092348907.jpg"]
    t3 = time.time()
    masks = propagate_masks(REF, BOX, [P001 / t for t in targets])
    t4 = time.time()
    for name, m in zip(targets, masks):
        overlay(P001 / name, m, PRED / f"prop_{name[:-4]}_pred.png")
        print(f"[传播] {name}  掩膜面积占比 {m.mean():.3f}")
    print(f"[传播] 1+3 帧共 {t4-t3:.1f}s")


if __name__ == "__main__":
    main()
