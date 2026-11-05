"""把 caliper 检测结果画在参照图上，供人在本机肉眼核对（检测器是否命中/误检）。

用法：python scripts/caliper_overlay.py P004 P005 ...
先用 ref-review 人工选提示图并确认 ROI；未完成的图不检测。
输出：data/_qc/<pid>_<图名>.png（data/ 在 .gitignore 里，含真实影像，禁止截图/外传）。
十字中心画红圈+编号，候选框画绿框。只用于调参核对，不参与标注流程。
"""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import reference  # noqa: E402


def main(pids: list[str]) -> None:
    out_dir = ROOT / "data" / "_qc"
    if not out_dir.exists():
        out_dir.mkdir()
    for pid in pids:
        patient_dir = ROOT / "data" / "patients" / pid
        states = reference.load_review(patient_dir)["images"]
        for name, state in states.items():
            if state.get("selected") is not True or state.get("roi_confirmed") is not True:
                continue
            f = reference.resolve_image(patient_dir, name)
            if state.get("sha256") != reference._digest(f):
                raise ValueError("图像变化，旧区域确认已失效，请先 ref-review")
            img = cv2.imread(str(f))
            r = reference.detect_review(patient_dir, name, selected=True,
                                        roi=state["roi"], roi_confirmed=True)
            for i, (cx, cy) in enumerate(r["centers"], 1):
                cv2.circle(img, (cx, cy), 14, (0, 0, 255), 2)
                cv2.putText(img, str(i), (cx + 16, cy - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)
            for x1, y1, x2, y2 in r["boxes"]:
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            out = out_dir / f"{pid}_{f.stem}.png"
            if not cv2.imwrite(str(out), img):
                sys.exit(f"写图失败: {out}")
            print(f"{out.relative_to(ROOT)}  十字 n={r['n']}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["P001", "P004", "P005", "P006", "P007"])
