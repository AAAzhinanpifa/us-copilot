"""生成合成测试患者 P002（无参照）/ P003（报告与参照不符）。全部合成，无真实数据。

用法：python make_test_patients.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1] / "data" / "patients"


def gray_image(path: Path, lesion_center=None) -> None:
    rng = np.random.default_rng(7)
    img = (rng.random((600, 800)) * 40 + 110).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    if lesion_center:
        cv2.ellipse(img, lesion_center, (90, 60), 10, 0, 360, 60, -1)
    cv2.imwrite(str(path), img)


def make_pdf(path: Path, text: str) -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, text)
    pdf.output(str(path))


def main() -> None:
    # P002：无参照（测试 Skill 停手条件 case-2）
    p2 = ROOT / "P002"
    p2.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        gray_image(p2 / f"img_{i+1:03d}.jpg", lesion_center=(400, 300))
    make_pdf(p2 / "report.pdf",
             "Ultrasound Report\nFindings: hypoechoic area. "
             "No annotated reference image stored for this patient.")

    # P003：报告说病灶在外上，参照图里病灶画在左下（测试 case-3 报告与图像不符）
    p3 = ROOT / "P003"
    (p3 / "ref").mkdir(parents=True, exist_ok=True)
    gray_image(p3 / "img_001.jpg", lesion_center=(400, 300))
    gray_image(p3 / "ref" / "ref_01.jpg", lesion_center=(150, 480))
    (p3 / "ref" / "ref_01.json").write_text(json.dumps({
        "version": "5.0.1", "flags": {},
        "shapes": [{"label": "lesion",
                    "points": [[100, 430], [200, 430], [200, 530], [100, 530]],
                    "shape_type": "polygon", "group_id": None, "flags": {}}],
        "imagePath": "ref_01.jpg", "imageData": None,
        "imageHeight": 600, "imageWidth": 800}, indent=2), encoding="utf-8")
    make_pdf(p3 / "report.pdf",
             "Ultrasound Report\nFindings: lesion located at left breast "
             "1 o'clock (upper-outer quadrant), size 1.2 x 0.8 cm.")

    print("P002（无参照）/ P003（报告与参照不符）已生成于", ROOT)


if __name__ == "__main__":
    main()
