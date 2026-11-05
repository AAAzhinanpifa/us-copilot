"""本机批量：PDF 全部嵌入图 → 自动选图/选框，交付到 data/_qc/caliper_auto_v1/。

用法：
  python scripts/caliper_auto_batch.py P001 P004 P005 P006 P007
  python scripts/caliper_auto_batch.py --pids P001,P004

不覆盖旧运行目录；不写人工确认字段；不启动 MedSAM2；不覆盖患者标注。
候选框不是 ground_truth；未有独立真值前不得宣称准确率/IoU。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import caliper, patients, reference  # noqa: E402

OUT_ROOT = ROOT / "data" / "_qc" / "caliper_auto_v1"
STATUS_COLOR = {
    "machine_auto": (40, 160, 70),
    "needs_review": (30, 140, 220),
    "not_selected": (120, 120, 120),
}


def _run_dir() -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = OUT_ROOT / f"run_{stamp}"
    if path.exists():
        path = OUT_ROOT / f"run_{stamp}_{int(time.time())}"
    path.mkdir()
    return path


def _draw_overlay(img_bgr, result: dict) -> np.ndarray:
    out = img_bgr.copy()
    roi = result.get("roi")
    if roi:
        x1, y1, x2, y2 = map(int, roi)
        cv2.rectangle(out, (x1, y1), (x2, y2), (180, 120, 40), 2)
    for i, det in enumerate(result.get("detections") or [], 1):
        x, y = int(det["x"]), int(det["y"])
        color = (0, 0, 220) if det.get("style") == "x" else (200, 180, 0)
        if det.get("color") == "cyan":
            color = (200, 200, 0)
        cv2.circle(out, (x, y), 12, color, 2)
        cv2.putText(out, str(i), (x + 14, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    for g in result.get("groups") or []:
        box = g.get("box") if isinstance(g, dict) else None
        if not box and isinstance(g, list):
            continue
        if box:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(out, (x1, y1), (x2, y2), (40, 180, 40), 2)
            gid = g.get("id", "")
            cv2.putText(out, gid, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 180, 40), 2)
    for box in result.get("boxes") or []:
        if result.get("groups"):
            break
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 180, 40), 2)
    status = result.get("status", "?")
    cv2.putText(out, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                STATUS_COLOR.get(status, (255, 255, 255)), 2)
    return out


def _contact_sheet(overlays: list[tuple[str, np.ndarray, str]], cols=3) -> np.ndarray:
    if not overlays:
        return np.full((120, 400, 3), 240, np.uint8)
    thumbs = []
    for name, img, status in overlays:
        h, w = img.shape[:2]
        scale = 320 / max(w, h)
        t = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
        canvas = np.full((360, 340, 3), 245, np.uint8)
        canvas[30:30 + t.shape[0], 10:10 + t.shape[1]] = t
        cv2.putText(canvas, f"{status}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    STATUS_COLOR.get(status, (0, 0, 0)), 1)
        short = name if len(name) < 40 else "…" + name[-38:]
        cv2.putText(canvas, short, (10, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1)
        thumbs.append(canvas)
    rows = (len(thumbs) + cols - 1) // cols
    cell_h, cell_w = thumbs[0].shape[:2]
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 230, np.uint8)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = t
    return sheet


def _serialize(result: dict) -> dict:
    """JSON 友好；明确标记非真值。"""
    out = {k: result[k] for k in result if k != "suggestion"}
    out["suggestion"] = {k: result.get("suggestion", {}).get(k)
                         for k in ("roi", "method", "note")}
    out["is_ground_truth"] = False
    return out


def process_pid(pid: str, root: Path, run_dir: Path) -> dict:
    d = patients.safe_pid_dir(root, pid)
    patient_out = run_dir / pid
    patient_out.mkdir()
    overlay_dir = patient_out / "overlays"
    overlay_dir.mkdir()
    report = reference.auto_process_patient(d, extract=True)
    records = []
    anomalies = []
    sheet_items = []
    for i, r in enumerate(report["results"]):
        rec = _serialize(r)
        # 来源索引：从候选文件名解析 pdf_tag / xref
        name = Path(r["image"]).name
        source = {"relative_path": r["image"], "filename": name}
        if name.startswith("pdf_") and "_" in name:
            parts = name.split("_")
            if len(parts) >= 3:
                source["pdf_tag"] = parts[1]
                source["xref"] = Path(parts[2]).stem
        rec["source"] = source
        records.append(rec)
        if r["status"] != "machine_auto":
            anomalies.append({
                "image": r["image"], "status": r["status"],
                "reasons": r.get("reasons", []), "n": r.get("n", 0),
                "note": r.get("note", ""),
            })
        img_path = reference.resolve_image(d, r["image"])
        img = cv2.imread(str(img_path))
        if img is None:
            anomalies.append({"image": r["image"], "status": "failed",
                              "reasons": ["imread_failed"], "n": 0, "note": "读图失败"})
            continue
        overlay = _draw_overlay(img, r)
        out_name = f"{i:03d}_{Path(r['image']).stem}_{r['status']}.jpg"
        out_path = overlay_dir / out_name
        if not cv2.imwrite(str(out_path), overlay):
            raise IOError(f"写叠加图失败: {out_path}")
        sheet_items.append((r["image"], overlay, r["status"]))
    sheet = _contact_sheet(sheet_items)
    sheet_path = patient_out / "contact_sheet.png"
    if not cv2.imwrite(str(sheet_path), sheet):
        raise IOError(f"写联系表失败: {sheet_path}")
    (patient_out / "results.json").write_text(
        json.dumps({"pid": pid, "counts": report["counts"], "n_candidates": report["n_candidates"],
                    "extracted": report["extracted"], "policy_version": report["policy_version"],
                    "algorithm_version": report["algorithm_version"],
                    "results": records, "is_ground_truth": False,
                    "note": report["note"]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (patient_out / "anomalies.json").write_text(
        json.dumps(anomalies, ensure_ascii=False, indent=2), encoding="utf-8")
    # 简易 HTML 入口（仅本机）
    rows = "".join(
        f"<tr><td>{r['status']}</td><td>{r['n']}</td><td>{r['image']}</td>"
        f"<td>{','.join(r.get('reasons') or [])}</td></tr>" for r in records)
    (patient_out / "index.html").write_text(
        f"<!doctype html><meta charset=utf-8><title>{pid} caliper auto</title>"
        f"<h1>{pid}</h1><p>自动通过 {report['counts'].get('machine_auto',0)} / "
        f"待复核 {report['counts'].get('needs_review',0)} / "
        f"暂不入选 {report['counts'].get('not_selected',0)} "
        f"（候选 {report['n_candidates']}）。不是真值。</p>"
        f"<p><a href='contact_sheet.png'>联系表</a> · "
        f"<a href='results.json'>results.json</a> · "
        f"<a href='anomalies.json'>异常列表</a> · "
        f"<a href='overlays/'>叠加图目录</a></p>"
        f"<table border=1 cellpadding=4><tr><th>状态</th><th>点数</th><th>图</th><th>原因</th></tr>"
        f"{rows}</table>",
        encoding="utf-8")
    return {"pid": pid, "n_candidates": report["n_candidates"], "counts": report["counts"],
            "n_anomalies": len(anomalies), "dir": str(patient_out),
            "zero_box": [r["image"] for r in records if not r.get("boxes")],
            "failed": [a["image"] for a in anomalies if a["status"] == "failed"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="五患者 caliper 自动选图/选框批量交付")
    ap.add_argument("pids", nargs="*", help="患者号")
    ap.add_argument("--pids", dest="pids_csv", help="逗号分隔患者号")
    ap.add_argument("--root", default=str(ROOT / "data" / "patients"))
    args = ap.parse_args(argv)
    pids = list(args.pids)
    if args.pids_csv:
        pids += [p.strip() for p in args.pids_csv.split(",") if p.strip()]
    if not pids:
        pids = ["P001", "P004", "P005", "P006", "P007"]
    root = Path(args.root)
    run_dir = _run_dir()
    summary = {"run_dir": str(run_dir), "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "policy_version": reference.AUTO_POLICY_VERSION,
               "algorithm_version": caliper.ALGORITHM_VERSION,
               "is_ground_truth": False,
               "note": "机器自动结果；confirmation_source=machine_auto 不是人工确认，也不是独立真值。",
               "patients": []}
    for pid in pids:
        print(f"== {pid}")
        info = process_pid(pid, root, run_dir)
        summary["patients"].append(info)
        c = info["counts"]
        print(f"   候选 {info['n_candidates']}  auto={c.get('machine_auto',0)}  "
              f"review={c.get('needs_review',0)}  skip={c.get('not_selected',0)}  "
              f"零框 {len(info['zero_box'])}")
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "README.txt").write_text(
        "本目录为 caliper 自动选图/选框本机交付物。\n"
        "- 每患者 contact_sheet.png / overlays/ / results.json / anomalies.json / index.html\n"
        "- summary.json 含五患者汇总\n"
        "- 不是 ground_truth；禁止上传；勿把候选框写入患者标注目录\n"
        f"- 打开入口：{run_dir}/summary.json 与各患者 index.html\n",
        encoding="utf-8")
    print(f"\n交付目录: {run_dir}")
    print(f"总览: {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
