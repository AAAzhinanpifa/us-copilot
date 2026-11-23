"""文件夹流水线结果的人工环节（core，不含 HTTP）：读报告、给两标记写人拉的框、对就绪项分割。

规则来源：docs/一键标注流水线_入口与分流规则_20261123.md §5 第 5–6 步 + AGENTS.md §4.14 P0。
铁律：
- 只改 `data/_qc/**/report.json`（本机、gitignore），不改原图、不写患者目录（分割除外，见下）；
- 两标记的框只能来自人（`source="human_box"`），**禁止**从两个端点推框；必须显式确认；
- 分割沿用 folder_pipeline 的写入保护：输入目录不在 data/patients/ 下需显式 allow_external_write；
  已有 JSON 一律不覆盖（可能含人工修正），记 skipped=already_annotated。
"""
import json
from datetime import datetime
from pathlib import Path

import cv2

from . import folder_pipeline, labelme_io
from .annotate import preannotate

HUMAN_BOX_SOURCE = "human_box"
MIN_BOX_SIDE = 8                      # 框的最短边（像素）；更小几乎一定是误拖


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path: Path, report: dict) -> None:
    labelme_io.atomic_write_text(
        Path(path), json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def list_folder_reports(root) -> list[dict]:
    """列出 <root>/<folder_id>/report.json（不含根目录总报告）。只读。"""
    root = Path(root)
    out = []
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        rp = d / "report.json"
        if not rp.is_file():
            continue
        try:
            r = _read(rp)
        except (OSError, ValueError):
            continue
        out.append({
            "folder_id": r.get("folder_id", d.name), "dir": d.name, "report_path": str(rp),
            "status": r.get("status"), "n_input": r.get("n_input"),
            "n_four_marks": len(r.get("four_marks_drafts", [])),
            "n_two_marks": len(r.get("two_marks_pending", [])),
            "n_two_marks_boxed": sum(1 for t in r.get("two_marks_pending", []) if t.get("human_box")),
            "n_excluded_color": len(r.get("excluded_color", [])),
            "n_needs_review": len(r.get("needs_review", [])),
        })
    return out


def load_report(root, folder_dir: str) -> tuple[dict, Path]:
    """按目录名读报告；目录名不能带路径分隔，避免越出 root。"""
    if not folder_dir or Path(folder_dir).name != folder_dir or folder_dir in (".", ".."):
        raise ValueError("非法的报告目录名")
    rp = Path(root) / folder_dir / "report.json"
    if not rp.is_file():
        raise FileNotFoundError(f"没有这份报告: {folder_dir}")
    return _read(rp), rp


def pair_images(report: dict, pair_index: int) -> dict:
    """报告里第 i 个配对的白名单图像路径（页面只允许读这些）。"""
    pairs = report.get("pairs", [])
    if not isinstance(pair_index, int) or not 0 <= pair_index < len(pairs):
        raise ValueError("配对序号越界")
    e = pairs[pair_index]
    paths = {"measured": e.get("measured"), "clean_twin": e.get("clean_twin")}
    if not paths["measured"] or not paths["clean_twin"]:
        raise ValueError("该配对没有测量帧/孪生帧（如 duplicate）")
    return paths


def _check_box(box, w: int, h: int) -> list[int]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("box 必须是 [x1,y1,x2,y2]")
    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    except (TypeError, ValueError) as exc:
        raise ValueError("box 坐标必须是数字") from exc
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        raise ValueError(f"box 超出图像范围 {w}×{h}")
    if x2 - x1 < MIN_BOX_SIDE or y2 - y1 < MIN_BOX_SIDE:
        raise ValueError(f"box 太小（每边至少 {MIN_BOX_SIDE} 像素）")
    return [x1, y1, x2, y2]


def save_human_box(report_path, measured: str, box, *, confirmed: bool,
                   reviewer: str = "") -> dict:
    """给一个 two_marks_pending 写人拉的框，状态 → human_box_ready。

    - confirmed 必须显式为 True（拖完框不等于确认）；
    - 只接受报告里已有的两标记条目（按 measured 路径匹配）；
    - 框必须在图内、两边 ≥8 像素；端点是否落在框内只记 `endpoints_inside`，不拦；
    - 重画覆盖时旧框进 `history`，不丢；框来源固定记 human_box，绝不由端点推出。
    """
    if confirmed is not True:
        raise ValueError("必须显式确认（confirmed=True）才写入人拉的框")
    rp = Path(report_path)
    report = _read(rp)
    entry = next((t for t in report.get("two_marks_pending", [])
                  if t.get("measured") == measured), None)
    if entry is None:
        raise ValueError("报告里没有这个两标记条目（只有 two_marks_pending 能拉框）")
    img = cv2.imread(str(entry["clean_twin"]))
    if img is None:
        raise FileNotFoundError(f"读不到孪生帧: {entry['clean_twin']}")
    h, w = img.shape[:2]
    box = _check_box(box, w, h)
    ends = entry.get("endpoints") or []
    inside = bool(ends) and all(box[0] <= x <= box[2] and box[1] <= y <= box[3] for x, y in ends)
    record = {"box": box, "source": HUMAN_BOX_SOURCE, "confirmed": True,
              "confirmed_at": datetime.now().isoformat(timespec="seconds"),
              "reviewer": reviewer or None, "image_size": [w, h],
              "endpoints_inside": inside}
    old = entry.get("human_box")
    if old:
        record["history"] = (old.get("history") or []) + [
            {k: old[k] for k in ("box", "confirmed_at") if k in old}]
    entry["human_box"] = record
    entry["state"] = "human_box_ready"
    for e in report.get("pairs", []):
        if e.get("measured") == measured:
            e["classification"] = "human_box_ready"
    _refresh_status(report)
    _write(rp, report)
    return record


def _refresh_status(report: dict) -> None:
    pending = [t for t in report.get("two_marks_pending", []) if not t.get("human_box")]
    if report.get("two_marks_pending") and not pending and report.get("status") == "two_marks_pending":
        report["status"] = "human_box_ready"
    elif pending and report.get("status") == "human_box_ready":
        report["status"] = "two_marks_pending"
    report["n_needs_review"] = len(report.get("needs_review", []))


def _segment_one(d: Path, item: dict, box, label: str, report: dict) -> None:
    try:
        r = preannotate(d, lesions=[{"label": label, "box": box}],
                        image=item["clean_twin"], require_reference=False)
    except FileExistsError:
        item["skipped"] = "already_annotated"
        item["json_path"] = str(Path(item["clean_twin"]).with_suffix(".json"))
        return
    except (ValueError, FileNotFoundError, IOError) as exc:
        report.setdefault("needs_review", []).append(
            {"pair": [item["measured"], item["clean_twin"]],
             "reasons": [f"segmentation_failed:{exc}"]})
        return
    item["segment_result"] = {"status": r["status"], "backend": r["backend"],
                              "n_shapes": r["n_shapes"]}
    if r["status"] in ("empty_mask", "partial"):
        report.setdefault("needs_review", []).append(
            {"pair": [item["measured"], item["clean_twin"]],
             "reasons": [f"segmentation_{r['status']}"]})
    if r.get("json_path"):
        item["segmented"] = True
        item["json_path"] = r["json_path"]


def segment_ready(report_path, label: str, *, allow_external_write: bool = False) -> dict:
    """对就绪项分割：未分割的四标记草稿 + 已确认人拉框的两标记。

    label 必填（mass/cystic/mixed）；分割落在输入文件夹（report.source_dir），
    保护规则与 folder_pipeline.run_folder 一致。已有 JSON 不覆盖。返回统计。
    """
    if not label:
        raise ValueError("segment 需要显式给 label（mass/cystic/mixed）")
    rp = Path(report_path)
    report = _read(rp)
    d = Path(report.get("source_dir", "")).resolve()
    if not d.is_dir():
        raise FileNotFoundError("报告里的 source_dir 不存在，无法落分割结果")
    if not allow_external_write and not folder_pipeline._inside_patients_root(d):
        raise ValueError("segment 会往输入文件夹写 JSON 与中间目录，而它不在 data/patients/ 脱敏目录内；"
                         "确认可写请传 allow_external_write=True")
    n_before = len(report.get("needs_review", []))
    todo4 = [x for x in report.get("four_marks_drafts", [])
             if not x.get("segmented") and not x.get("skipped")]
    todo2 = [x for x in report.get("two_marks_pending", [])
             if x.get("human_box") and not x.get("segmented") and not x.get("skipped")]
    for x in todo4:
        _segment_one(d, x, x["box"], label, report)
    for x in todo2:
        _segment_one(d, x, x["human_box"]["box"], label, report)
    all_items = report.get("four_marks_drafts", []) + report.get("two_marks_pending", [])
    done = all(x.get("segmented") or x.get("skipped") for x in report.get("four_marks_drafts", [])) and \
        all(x.get("segmented") or x.get("skipped") or not x.get("human_box")
            for x in report.get("two_marks_pending", []))
    waiting = [t for t in report.get("two_marks_pending", []) if not t.get("human_box")]
    if len(report.get("needs_review", [])) > n_before:
        report["status"] = "needs_review"
    elif waiting:
        report["status"] = "two_marks_pending"
    elif done and all_items:
        report["status"] = "completed"
    report["n_needs_review"] = len(report.get("needs_review", []))
    _write(rp, report)
    return {"n_attempted": len(todo4) + len(todo2),
            "n_segmented": sum(1 for x in todo4 + todo2 if x.get("segmented")),
            "n_skipped_existing": sum(1 for x in todo4 + todo2 if x.get("skipped")),
            "n_waiting_box": len(waiting), "status": report["status"]}
