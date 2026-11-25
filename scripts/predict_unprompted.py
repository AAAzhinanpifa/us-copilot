"""用已有公开数据定位模型为 no_twin 无提示帧生成机器候选（不写原图/标注）。

候选仅供后续机器分割与最终统一审查；没有候选不代表人工确认无病灶。
用法：
python scripts/predict_unprompted.py --report-root data/_qc/demo_20261124 \
  --checkpoint /Users/zxy/busseg/runs_multiseed/busbra/D_e50_aug_s42/best.pth [--limit 10]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from us_copilot_core.localizer import predict_candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-root", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--folder", help="只处理指定报告目录名")
    ap.add_argument("--limit", type=int, default=0, help="每文件夹最多处理多少张；0=全部")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()
    reports = sorted(args.report_root.glob("*/report.json"))
    if args.folder:
        reports = [p for p in reports if p.parent.name == args.folder]
    if not reports:
        raise FileNotFoundError("没有找到报告")
    (args.report_root / "candidates").mkdir(parents=True, exist_ok=True)
    for rp in reports:
        report = json.loads(rp.read_text(encoding="utf-8"))
        roi_by = {x["image"]: x["roi"] for x in report.get("roi", [])}
        images = [report["source_dir"] + "/" + name for name in report.get("no_twin", [])
                  if not (Path(report["source_dir"]) / name).with_suffix(".json").exists()]
        if args.limit:
            images = images[:args.limit]
        candidates, no_candidate = [], []
        for i, image in enumerate(images):
            if not Path(image).is_file():
                continue
            found = predict_candidates(image, args.checkpoint, roi=roi_by.get(Path(image).name),
                                       threshold=args.threshold)
            if not found:
                no_candidate.append(Path(image).name)
            for j, c in enumerate(found):
                candidates.append({"id": f"m_{Path(image).stem}_{j}", "image": image, **c})
            print(f"{rp.parent.name} [{i + 1}/{len(images)}] {Path(image).name}: {len(found)} 候选", flush=True)
        payload = {"detector": {"model": "ResUNet34-BUSBRA-D_e50_aug_s42",
                                "checkpoint": str(args.checkpoint), "dataset": "BUS-BRA",
                                "threshold": args.threshold, "role": "coarse_localizer",
                                "note": "候选框为机器草稿，非已校准置信度；需最终统一审查"},
                   "candidates": candidates,
                   "n_images_scanned": len(images), "n_no_candidate": len(no_candidate),
                   "no_candidate_images": no_candidate}
        out = args.report_root / "candidates" / f"{rp.parent.name}.json"
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"写入 {out}：{len(candidates)} 候选，{len(no_candidate)} 张未检出（未检出≠人工判无病灶）", flush=True)


if __name__ == "__main__":
    main()
