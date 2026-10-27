"""CLI：没有 agent 也能用的组员路径（架构规则 2）。

用法：
  python -m us_copilot_core.cli patients
  python -m us_copilot_core.cli report P001
  python -m us_copilot_core.cli preannotate P001
  python -m us_copilot_core.cli recycle P001
  python -m us_copilot_core.cli flywheel
"""
import argparse
import json
import os
import sys
from pathlib import Path

from . import flywheel, infer, labelme_io, patients, recycle as recycle_mod
from . import report as report_mod

ROOT = Path(__file__).resolve().parents[1] / "data" / "patients"


def _root() -> Path:
    return Path(os.environ.get("US_ROOT", str(ROOT)))


def main() -> None:
    ap = argparse.ArgumentParser(prog="us-copilot",
                                 description="超声标注副驾驶（无 agent 路径）")
    ap.add_argument("cmd", choices=["patients", "report", "preannotate",
                                    "recycle", "flywheel"])
    ap.add_argument("pid", nargs="?", help="患者编号，如 P001")
    ap.add_argument("--box", help="medsam2 用：caliper 框 x1,y1,x2,y2（原坐标）")
    ap.add_argument("--image", help="medsam2 用：要分割的图像路径（缺省=参照帧）")
    a = ap.parse_args()

    if a.cmd == "patients":
        print(json.dumps(patients.list_patients(_root()), ensure_ascii=False, indent=2))

    elif a.cmd == "report":
        rep = report_mod.read_report(patients.safe_pid_dir(_root(), a.pid))
        rep["text"] = rep["text"][:400] + ("…" if len(rep["text"]) > 400 else "")
        print(json.dumps(rep, ensure_ascii=False, indent=2))

    elif a.cmd == "preannotate":
        import cv2
        d = patients.safe_pid_dir(_root(), a.pid)
        rep = report_mod.read_report(d)
        if not rep["ref_images"]:
            sys.exit("✋ 无参照图（n_ref=0）。先确认报告标注形式，不要盲传播。")
        # medsam2 模式：--box（caliper 框，原坐标），只分割 --image 指定帧（缺省=参照帧）
        box = None
        targets = [a.image] if a.image else None
        if infer.get_backend() == "medsam2":
            if a.box is None:
                sys.exit("✋ medsam2 后端需要 --box x1,y1,x2,y2（从报告 caliper 读出）。"
                         "示例：--box 290,160,800,500")
            box = tuple(float(v) for v in a.box.split(","))
        preds = infer.predict_masks(rep["ref_images"][0], d,
                                    targets=targets, box=box)
        n_saved = 0
        for p in preds:
            m = cv2.imread(p["mask_path"], cv2.IMREAD_GRAYSCALE)
            doc = labelme_io.mask_to_labelme((m > 0).astype("uint8"), p["image"])
            polys = [s["points"] for s in doc["shapes"]]
            if polys:
                labelme_io.save_annotation(d, p["image"], polys, ai_baseline=True)
                n_saved += 1
        print(f"预标注完成：推理 {len(preds)} 张，写入 {n_saved} 个 labelme JSON "
              f"（backend={infer.get_backend()}）。下一步：labelme 打开该文件夹人工修正。")

    elif a.cmd == "recycle":
        r = recycle_mod.recycle(patients.safe_pid_dir(_root(), a.pid))
        print(f"回收完成：{r['n']} 条修正已入回流库（_corrections.jsonl）")

    elif a.cmd == "flywheel":
        print(json.dumps(flywheel.build_curves(_root()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
