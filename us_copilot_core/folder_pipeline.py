"""文件夹级一键标注流水线：按规则文档 §2 状态机编排（core，不写适配器）。

规则唯一来源：docs/一键标注流水线_入口与分流规则_20261123.md。
本次实现 §5 第 1–4 步（配对/差分、暖色排除、坐标映射、编排与报告）；
第 5 步查看页与第 6 步人工环节不在本模块。

铁律：真实影像与患者标识不进 git；排除只写报告不删原图；报告默认只写
data/_qc/folder_pipeline/（已 gitignore）；两标记永不自动组框/分割。
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import caliper, labelme_io, reference, twin_matching
from .annotate import preannotate

DEFAULT_OUT_ROOT = Path(__file__).resolve().parents[1] / "data" / "_qc" / "folder_pipeline"


def _ensure_dir(p: Path) -> None:
    if not p.exists():
        p.mkdir(parents=True)


def _jsonable(o):
    """numpy 数值 → Python 原生类型，浮点四舍五入，保证 JSON 可落盘。"""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def _scan_images(d: Path) -> list[Path]:
    """folder 根目录 + ref/ 子目录的 *.jpg/*.png（ref/ 里可能有 PDF 嵌入件副本）。"""
    out = sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
    ref = d / "ref"
    if ref.is_dir():
        out += sorted(ref.glob("*.jpg")) + sorted(ref.glob("*.png"))
    return out


def run_folder(folder, out_dir=None, *, segment=False, label=None) -> dict:
    """单文件夹状态机：A 暖色筛查 → B ROI → C 配对 → D 差分标记 → E 分割（可选）。

    - segment=True 必须显式给 label；只对分组无歧义的 four_marks 对在 clean_twin
      上 preannotate（box 为原图坐标，clean_twin 与 measured 同尺寸同坐标）。
    - 两标记只记两端点（two_marks_pending），禁止组框、永不自动分割。
    - 无任何可靠 paired 对 → folder status="no_twin"，整组停止，不留任何标注草稿。
    - 返回报告 dict 并落盘 <out_dir>/report.json；out_dir 缺省
      data/_qc/folder_pipeline/<目录名>/（已 gitignore）。
    """
    d = Path(folder).resolve()
    if not d.is_dir():
        raise FileNotFoundError(f"文件夹不存在: {d}")
    if segment and not label:
        raise ValueError("segment=True 需要显式给 label（mass/cystic/mixed）；两标记永不自动分割")

    images = _scan_images(d)
    report = {"folder_id": d.name, "status": None, "n_input": len(images),
              "excluded_color": [], "color_review": [], "roi": [], "pairs": [],
              "two_marks_pending": [], "four_marks_drafts": [], "no_twin": [],
              "needs_review": []}

    imgs = {}
    for p in images:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            report["needs_review"].append({"image": p.name, "reasons": ["unreadable_image"]})
            continue
        imgs[p] = img

    # A 暖色/彩色筛查：排除发生在配对之前；只写报告不删原图
    remaining = []
    for p in sorted(imgs):
        screen = twin_matching.color_screen(imgs[p])
        if screen["status"] == "exclude_color":
            report["excluded_color"].append(
                {"image": p.name, "stage": "entry", "reason": "entry_color_screen",
                 "screen": screen})
        elif screen["status"] == "needs_review":
            report["color_review"].append({"image": p.name, "screen": screen})
            report["needs_review"].append(
                {"image": p.name, "reasons": ["entry_color_needs_review"]})
        else:
            remaining.append(p)

    # B 超声有效区：只存 ROI 参数，不写图；失败转人工
    ok = []
    for p in remaining:
        suggestion = reference.suggest_roi(imgs[p])
        if suggestion.get("roi") is None:
            report["needs_review"].append({"image": p.name, "reasons": ["roi_missing"]})
            continue
        report["roi"].append({"image": p.name, "roi": suggestion["roi"],
                              "method": suggestion["method"]})
        ok.append(p)

    # C 孪生配对（duplicate 也会被报告，但绝不算孪生）
    pairs = twin_matching.find_twin_pairs([str(p) for p in ok])
    report["pairs"] = pairs
    involved = set()
    for e in pairs:
        involved.add(Path(e["image_a"]).name)
        involved.add(Path(e["image_b"]).name)
        if e["status"] == "ambiguous":
            report["needs_review"].append(
                {"pair": [Path(e["image_a"]).name, Path(e["image_b"]).name],
                 "reasons": ["ambiguous_pairing"]})
    report["no_twin"] = [p.name for p in ok if p.name not in involved]

    paired = [e for e in pairs if e["status"] == "paired"]
    report["ui_repeat_marks"] = []
    if paired:
        # D 差分标记 + 双保险色度复核。先给全部配对算标记，再做跨配对的
        # 重复位置过滤（单个配对内无从判断界面元素），最后统一分类。
        live = []
        for e in pairs:
            if e["status"] != "paired":
                continue
            a_img = imgs[Path(e["image_a"])]
            b_img = imgs[Path(e["image_b"])]
            roi = e["roi"]
            guard = twin_matching.pair_color_guard(a_img, b_img, roi)
            e["color_guard"] = {"status": guard["status"], "reasons": guard["reasons"],
                                "warm_px": guard["warm_px"],
                                "warm_blob_max_area": guard["warm_blob_max_area"],
                                "diff_warm_px": guard["diff_warm_px"]}
            if guard["status"] == "exclude_color":
                # 双保险（规则 A）：两张同为彩色孪生时差分只剩十字会骗过稀疏判据
                e["classification"] = "exclude_color"
                for name in (Path(e["measured"]).name, Path(e["clean_twin"]).name):
                    report["excluded_color"].append(
                        {"image": name, "stage": "post_pair", "reason": "post_pair_color_guard",
                         "detail": guard["reasons"]})
                continue
            e["marks"] = twin_matching.diff_marks(a_img, b_img, roi)
            live.append(e)
        report["ui_repeat_marks"] = twin_matching.flag_repeated_marks(
            [e["marks"] for e in live])
        for e in live:
            marks = e["marks"]
            crosses = [m for m in marks if m["kind"] == "cross"]
            e["n_cross_marks"] = len(crosses)
            e["n_marks"] = len(marks)
            names = [Path(e["measured"]).name, Path(e["clean_twin"]).name]
            if len(crosses) == 4:
                boxes = caliper.crosses_to_boxes([m["center"] for m in crosses])
                if not boxes:
                    e["classification"] = "needs_review"
                    report["needs_review"].append(
                        {"pair": names, "reasons": ["four_marks_degenerate_box"]})
                    continue
                e["classification"] = "four_marks"
                report["four_marks_drafts"].append(
                    {"measured": e["measured"], "clean_twin": e["clean_twin"],
                     "centers": [list(m["center"]) for m in crosses],
                     "box": [int(v) for v in boxes[0]],
                     "segmented": False, "json_path": None,
                     "note": "四标记候选框（measured 读框、clean_twin 分割）；"
                             "人工抽查点位后仍是草稿。"})
            elif len(crosses) == 2:
                e["classification"] = "two_marks_pending"
                report["two_marks_pending"].append(
                    {"measured": e["measured"], "clean_twin": e["clean_twin"],
                     "endpoints": [list(m["center"]) for m in crosses],
                     "note": "两标记只记测量线两端点，禁止自动组框；第二天由人看图拉框，"
                             "框来源记 human_box 后才允许分割。"})
            else:
                e["classification"] = "needs_review"
                report["needs_review"].append(
                    {"pair": names, "reasons": [f"unexpected_cross_mark_count:{len(crosses)}"]})

    # E 分割（仅 segment=True 且 label 显式给出；两标记永不自动分割）
    if segment and label and report["four_marks_drafts"]:
        for draft in report["four_marks_drafts"]:
            try:
                r = preannotate(d, lesions=[{"label": label, "box": draft["box"]}],
                                image=draft["clean_twin"], require_reference=False)
            except (ValueError, FileExistsError, FileNotFoundError, IOError) as exc:
                report["needs_review"].append(
                    {"pair": [draft["measured"], draft["clean_twin"]],
                     "reasons": [f"segmentation_failed:{exc}"]})
                continue
            draft["segment_result"] = {"status": r["status"], "backend": r["backend"],
                                       "n_shapes": r["n_shapes"]}
            if r["status"] in ("empty_mask", "partial"):
                report["needs_review"].append(
                    {"pair": [draft["measured"], draft["clean_twin"]],
                     "reasons": [f"segmentation_{r['status']}"]})
            if r.get("json_path"):
                draft["segmented"] = True
                draft["json_path"] = r["json_path"]

    # 文件夹状态只反映"有没有可行动的结果"，不被单张图的复核项盖住：
    # 有草稿 → two_marks_pending / completed；没草稿但有配对待复核 → needs_review；
    # 其余 → no_twin。needs_review 明细与 n_needs_review 单独给出，不进状态优先级。
    # 要求分割却有草稿没出 JSON，则不能报 completed。
    has_drafts = bool(report["four_marks_drafts"] or report["two_marks_pending"])
    pair_review = any(e["status"] == "ambiguous" or e.get("classification") == "needs_review"
                      for e in pairs)
    seg_incomplete = segment and any(not d["segmented"] for d in report["four_marks_drafts"])
    if has_drafts:
        if seg_incomplete:
            report["status"] = "needs_review"
        elif report["two_marks_pending"]:
            report["status"] = "two_marks_pending"
        else:
            report["status"] = "completed"      # 机器通过 ≠ 人工确认
    elif pair_review:
        report["status"] = "needs_review"
    else:
        report["status"] = "no_twin"
    report["n_needs_review"] = len(report["needs_review"])

    report = _jsonable(report)
    out = Path(out_dir).resolve() if out_dir is not None else DEFAULT_OUT_ROOT / d.name
    _ensure_dir(out)
    report["report_path"] = str(out / "report.json")
    labelme_io.atomic_write_text(
        out / "report.json",
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return report


def run_folders(folders, out_dir=None, **kw) -> dict:
    """逐文件夹跑 run_folder；单文件夹异常捕获后继续下一个，失败写进总报告。

    out_dir 给定时每文件夹报告落 <out_dir>/<目录名>/report.json，总报告落
    <out_dir>/report.json；缺省全部落 data/_qc/folder_pipeline/（已 gitignore）。
    """
    folders = list(folders)
    total = {"n_folders": len(folders), "folders": [], "failed": []}
    for f in folders:
        try:
            per = Path(out_dir).resolve() / Path(f).name if out_dir is not None else None
            total["folders"].append(run_folder(f, per, **kw))
        except Exception as exc:            # noqa: BLE001 —— 单文件夹失败不阻断批次
            total["failed"].append({"folder": str(f),
                                    "error": f"{type(exc).__name__}: {exc}"})
    root = Path(out_dir).resolve() if out_dir is not None else DEFAULT_OUT_ROOT
    _ensure_dir(root)
    total = _jsonable(total)
    total["report_path"] = str(root / "report.json")
    labelme_io.atomic_write_text(
        root / "report.json",
        json.dumps(total, ensure_ascii=False, indent=2, allow_nan=False))
    return total
