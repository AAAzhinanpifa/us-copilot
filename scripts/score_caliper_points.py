"""用当前规则检测对照人工原图标点。只写 data/_qc，不改患者目录。

容差内一对一配对。输出是逐张计数，不是准确率。
"""
import json
import time
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import caliper, manual_truth, patients, reference  # noqa: E402

ULTRASOUND = (
    "P001/ref/ref_01.jpg",
    "P001/_ref_candidates/pdf_b544022108c7_0022.jpg",
    "P001/_ref_candidates/pdf_b544022108c7_0023.jpg",
    "P004/ref/ref_01.jpg",
    "P005/ref/ref_01.jpg",
    "P006/ref/ref_01.jpg",
    "P006/ref/ref_02.jpg",
    "P006/ref/ref_03.jpg",
    "P007/ref/ref_01.jpg",
    "P007/ref/ref_02.jpg",
)
TOLERANCE_PX = 15
PREVIOUS_RUN = ROOT / "data/_qc/caliper_auto_v1/run_20261031_182348"


def _previous_roi(key: str):
    pid, rel = key.split("/", 1)
    doc = json.loads((PREVIOUS_RUN / pid / "results.json").read_text(encoding="utf-8"))
    for item in doc["results"]:
        if item["image"] == rel:
            return item.get("roi")
    raise KeyError(key)


def score(tolerance: float = TOLERANCE_PX) -> dict:
    truth = manual_truth.load_truth(manual_truth.truth_path(ROOT / "data" / "_qc"))
    rows = []
    for key in ULTRASOUND:
        mark = truth["images"][key]
        pid, rel = key.split("/", 1)
        patient = patients.safe_pid_dir(ROOT / "data" / "patients", pid)
        image = reference.resolve_image(patient, rel)
        if reference._digest(image) != mark["sha256"]:
            raise ValueError(f"{key} 的图像内容和人工标记时不一致")
        roi = _previous_roi(key)
        detected = caliper.detect_caliper_box(image, roi=roi)
        human = mark["points"]
        det_points = [[d["x"], d["y"]] for d in detected["detections"]]
        paired = manual_truth.match_points(human, det_points, tolerance)
        rows.append({
            "key": key,
            "no_markers": mark["no_markers"],
            "roi": roi,
            "human_points": human,
            "detected": detected["detections"],
            "recovered": detected.get("recovered"),
            "n_human": len(human),
            "n_detected": len(det_points),
            "n_matched": len(paired["matches"]),
            "n_missed": len(paired["missed"]),
            "n_extra": len(paired["extra"]),
            **paired,
        })
        print(f"{key}  人工{len(human)} 检出{len(det_points)} 对上{len(paired['matches'])} "
              f"漏{len(paired['missed'])} 多{len(paired['extra'])}")
    return {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "algorithm_version": caliper.ALGORITHM_VERSION,
            "tolerance_px": tolerance,
            "truth_file": str(manual_truth.truth_path(ROOT / "data" / "_qc")),
            "roi_source": str(PREVIOUS_RUN),
            "is_ground_truth": False,
            "note": "逐张点数。容差是事先定的 15 像素，不是准确率，也不能外推。",
            "images": rows,
            "totals": {"n_images": len(rows),
                       "n_human": sum(r["n_human"] for r in rows),
                       "n_detected": sum(r["n_detected"] for r in rows),
                       "n_matched": sum(r["n_matched"] for r in rows),
                       "n_missed": sum(r["n_missed"] for r in rows),
                       "n_extra": sum(r["n_extra"] for r in rows)}}


def main() -> None:
    out_dir = ROOT / "data" / "_qc" / "caliper_point_score" / time.strftime("run_%Y%m%d_%H%M%S")
    if not out_dir.exists():
        out_dir.mkdir(parents=True)
    result = score()
    path = out_dir / "score.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    totals = result["totals"]
    print(f"合计 图{totals['n_images']} 人工点{totals['n_human']} 检出{totals['n_detected']} "
          f"对上{totals['n_matched']} 漏{totals['n_missed']} 多{totals['n_extra']}")
    print(path)


if __name__ == "__main__":
    main()
