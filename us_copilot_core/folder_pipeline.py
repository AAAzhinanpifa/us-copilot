"""文件夹级一键标注流水线：按规则文档 §2 状态机编排（core，不写适配器）。

规则唯一来源：docs/一键标注流水线_入口与分流规则_20261123.md。
本次实现 §5 第 1–4 步（配对/差分、暖色排除、坐标映射、编排与报告）；
第 5 步查看页与第 6 步人工环节不在本模块。

铁律：真实影像与患者标识不进 git；排除只写报告不删原图；报告默认只写
data/_qc/folder_pipeline/（已 gitignore）；两标记永不自动组框/分割。
"""
import hashlib
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

from . import caliper, labelme_io, reference, twin_matching
from .annotate import preannotate
from .review_image_io import imread as review_imread, imwrite as review_imwrite

DEFAULT_OUT_ROOT = Path(__file__).resolve().parents[1] / "data" / "_qc" / "folder_pipeline"
PATIENTS_ROOT = Path(__file__).resolve().parents[1] / "data" / "patients"
_SAFE_ID = re.compile(r"P\d{3}[A-Za-z0-9_-]{0,8}")


def folder_alias(folder) -> str:
    """报告/输出目录用的脱敏名。

    输入文件夹名可能含身份标识：只有符合脱敏编号（P###…）的目录名原样使用，
    否则用路径哈希 `folder-<8位>`；真实路径只写进报告的 source_dir（本机、gitignore）。
    """
    d = Path(folder).resolve()
    if _SAFE_ID.fullmatch(d.name):
        return d.name
    return "folder-" + hashlib.sha1(str(d).encode("utf-8")).hexdigest()[:8]


def _inside_patients_root(d: Path) -> bool:
    try:
        d.relative_to(PATIENTS_ROOT.resolve())
        return True
    except ValueError:
        return False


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


def _fold_duplicates(paths, imgs):
    """像素逐位相同的文件只留一份（排序最靠前者）；返回 (保留列表, 折叠记录)。

    同一张图的重复副本（如 P004 的 150617909/150618563）若都进配对会被判一对多
    ambiguous，把本可自动处理的孪生对拦掉。折叠只影响配对输入，原文件不动。
    """
    groups = {}
    for p in paths:
        key = hashlib.sha1(imgs[p].tobytes()).hexdigest() + str(imgs[p].shape)
        groups.setdefault(key, []).append(p)
    kept, folded = [], []
    for g in groups.values():
        kept.append(g[0])
        if len(g) > 1:
            folded.append({"kept": g[0], "dropped": g[1:]})
    return sorted(kept), folded


def run_folder(folder, out_dir=None, *, segment=False, label=None,
               allow_external_write=False, segment_output_dir=None) -> dict:
    """单文件夹状态机：A 暖色筛查 → B ROI → C 配对 → D 差分标记 → E 分割（可选）。

    - segment=True 必须显式给 label；只对分组无歧义的 four_marks 对在 clean_twin
      上 preannotate（box 为原图坐标，clean_twin 与 measured 同尺寸同坐标）。
    - 分割会在输入文件夹里写 JSON/_ai_original/_predictions：只允许 data/patients/ 下的
      脱敏目录；其他目录（可能含真实姓名、是用户原件）需显式 allow_external_write=True。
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
    if segment and not allow_external_write and not _inside_patients_root(d):
        raise ValueError("segment 会往输入文件夹写 JSON 与中间目录，而它不在 data/patients/ 脱敏目录内；"
                         "确认可写（已备份/已脱敏）请传 allow_external_write=True")

    images = _scan_images(d)
    report = {"folder_id": folder_alias(d), "source_dir": str(d),
              "status": None, "n_input": len(images),
              "excluded_color": [], "excluded_non_ultrasound": [], "color_review": [],
              "non_ultrasound_hint": [],
              "roi": [], "pairs": [],
              "two_marks_pending": [], "four_marks_drafts": [], "no_twin": [],
              "needs_review": [], "duplicates_folded": [], "rejected_pairs": []}

    imgs = {}
    for p in images:
        img = review_imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            report["needs_review"].append({"image": p.name, "reasons": ["unreadable_image"]})
            continue
        imgs[p] = img

    # A0 非超声**可选提示**（2026-11-25 撤销自动排除）：
    # 自动闸门误杀有效超声图（P204 20211027140307444 全图暗 0.7201 压线过阈值，
    # 但中央区暗 0.373、std 35.1，有病灶+十字+测量线；77 张排除里 21 张疑似误杀）。
    # 现在只写 non_ultrasound_hint 供终审参考，**不拦流程、不进 excluded**：
    # 文字报告/黑边图照常走 ROI → 配对 → 定位 → MedSAM2，由人终审一键删除草稿。
    for p in sorted(imgs):
        hint = twin_matching.non_ultrasound_screen(imgs[p])
        if hint["status"] != "pass":
            report["non_ultrasound_hint"].append({"image": p.name, "screen": hint})
    # excluded_non_ultrasound 字段保留但恒为空（兼容旧读取方）；只彩色排除是真排除。

    # A 暖色/彩色筛查（唯一保留的自动排除）：排除发生在配对之前；只写报告不删原图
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
    roi_by_path = {}
    for p in remaining:
        suggestion = reference.suggest_roi(imgs[p])
        if suggestion.get("roi") is None:
            report["needs_review"].append({"image": p.name, "reasons": ["roi_missing"]})
            continue
        report["roi"].append({"image": p.name, "roi": suggestion["roi"],
                              "method": suggestion["method"]})
        roi_by_path[p] = suggestion["roi"]
        ok.append(p)

    # C 孪生配对（duplicate 也会被报告，但绝不算孪生）。先折叠逐像素相同的副本，
    # 避免同一张图的两份副本把真孪生拖成一对多 ambiguous。
    ok, folded = _fold_duplicates(ok, imgs)
    rejected = []
    pairs = twin_matching.find_twin_pairs(ok, imgs=imgs, rois=roi_by_path, rejected=rejected)
    for g in folded:
        report["duplicates_folded"].append(
            {"kept": g["kept"].name, "dropped": [x.name for x in g["dropped"]]})
        for x in g["dropped"]:       # 与旧行为一致：副本在 pairs 里留一条 duplicate 记录
            pairs.append({"image_a": str(g["kept"]), "image_b": str(x), "measured": None,
                          "clean_twin": None, "status": "duplicate", "dt_s": None,
                          "order_conflict": False,
                          "diff": {"frac_gt12": 0.0, "median": 0.0, "p90": 0.0,
                                   "note": "逐像素相同，配对前折叠"},
                          "roi": None,
                          "folded": True})
    report["rejected_pairs"] = [
        {**r, "image_a": Path(r["image_a"]).name, "image_b": Path(r["image_b"]).name}
        for r in rejected]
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
            # 阻塞用的 unknown 要有十字量级的面积：面积 6–9 的文字碎屑不算（否则 P005 整片转人工）
            unknown = [m for m in marks if m["kind"] == "unknown"
                       and m["area"] >= twin_matching.UNKNOWN_BLOCK_MIN_AREA]
            # 复核谁带十字：两侧十字臂对比度。叠加物在灰度上可亮可暗，不用亮度方向。
            sa, sb = twin_matching.cross_side_strengths(
                imgs[Path(e["image_a"])], imgs[Path(e["image_b"])], marks)
            s_meas, s_clean = ((sa, sb) if Path(e["measured"]) == Path(e["image_a"])
                               else (sb, sa))
            e["side_strength"] = {"measured": round(s_meas, 2), "clean_twin": round(s_clean, 2)}
            ratio = twin_matching.SIDE_STRENGTH_RATIO
            if crosses and s_clean > s_meas * ratio:
                if e.get("order_basis") == "timestamp":
                    # 时间戳说它晚，十字证据却在另一张：无法确定谁是带十字帧
                    e["order_conflict"] = True
                    e["classification"] = "needs_review"
                    report["needs_review"].append(
                        {"pair": names, "reasons": ["order_conflict_timestamp_vs_cross"]})
                    continue
                # 无时间戳的初判只靠亮度（不可靠）→ 按十字证据改判
                e["measured"], e["clean_twin"] = e["clean_twin"], e["measured"]
                e["side_strength"] = {"measured": round(s_clean, 2),
                                      "clean_twin": round(s_meas, 2), "swapped": True}
                names = [Path(e["measured"]).name, Path(e["clean_twin"]).name]
            elif crosses and s_meas <= s_clean * ratio:
                # 两侧十字证据差不多：谁带十字不明，转人工
                e["classification"] = "needs_review"
                report["needs_review"].append(
                    {"pair": names, "reasons": ["measured_side_undetermined"]})
                continue
            if unknown:
                # 有无法判定的标记（可能是未认出的十字）→ 个数不可信，不论 2 还是 4
                e["classification"] = "needs_review"
                report["needs_review"].append(
                    {"pair": names, "reasons": [f"unknown_marks_present:{len(unknown)}"]})
                continue
            if len(crosses) == 4:
                centers = [m["center"] for m in crosses]
                grouping = caliper.suggest_groups(centers)
                crossing = twin_matching.crossing_lines_pairing(centers)
                e["grouping"] = {"unique": grouping["unique"], "reason": grouping["reason"],
                                 "crossing_lines": crossing["ok"]}
                boxes = caliper.crosses_to_boxes(centers)
                if not boxes:
                    e["classification"] = "needs_review"
                    report["needs_review"].append(
                        {"pair": names, "reasons": ["four_marks_degenerate_box"]})
                    continue
                if not (grouping["unique"] or crossing["ok"]):
                    # 既不成矩形/平行四边形，也拆不出两条相交的测量径（含混入界面点）：不出框
                    e["classification"] = "needs_review"
                    report["needs_review"].append(
                        {"pair": names,
                         "reasons": [f"four_marks_not_a_group:{grouping['reason']}"]})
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
                                image=draft["clean_twin"], require_reference=False,
                                output_dir=segment_output_dir)
            except FileExistsError:
                # 重跑：该帧已有 JSON（可能含人工修正），不覆盖也不算分割失败
                draft["skipped"] = "already_annotated"
                draft["json_path"] = str(Path(draft["clean_twin"]).with_suffix(".json"))
                continue
            except (ValueError, FileNotFoundError, IOError) as exc:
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
    seg_incomplete = segment and any(not d["segmented"] and not d.get("skipped")
                                     for d in report["four_marks_drafts"])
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
    out = Path(out_dir).resolve() if out_dir is not None else DEFAULT_OUT_ROOT / report["folder_id"]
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
            per = Path(out_dir).resolve() / folder_alias(f) if out_dir is not None else None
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
