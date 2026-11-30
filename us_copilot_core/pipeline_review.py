"""文件夹流水线结果的人工环节（core，不含 HTTP）：读报告、给两标记写人拉的框、对就绪项分割。

规则来源：docs/一键标注流水线_入口与分流规则_20261123.md §5 第 5–6 步 + AGENTS.md §4.14 P0。
铁律：
- 只改 `data/_qc/**/report.json`（本机、gitignore），不改原图、不写患者目录（分割除外，见下）；
- 两标记的框只能来自人（`source="human_box"`），**禁止**从两个端点推框；必须显式确认；
- 分割沿用 folder_pipeline 的写入保护：输入目录不在 data/patients/ 下需显式 allow_external_write；
  已有 JSON 一律不覆盖（可能含人工修正），记 skipped=already_annotated；
- 无医生提示图（no_twin 队列）：机器定位器出框后**直接分割草稿**（不逐张确认机器框），
  人只在最后统一审查。候选状态机：
  machine_candidate →（segment_unprompted）needs_final_review →（accept）human_accepted；
  edit_box → human_edit_requested（留旧机器框/历史，不自动覆盖已有人工改动）；
  no_lesion / skip_unannotatable = 显式人工否定（JSON 不删、仅记状态，绝不当 accepted/可训练）；
  retry → 回 machine_candidate 待重试。几何来源永远 machine_box / human_box 分开留痕。
  未终审草稿（needs_final_review / human_edit_requested）**不算人工完成**；
  no_twin 仍表示无孪生自动标注，但不阻止人工查看候选队列。
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2

from . import folder_pipeline, labelme_io
from .annotate import preannotate
from .review_image_io import imread as review_imread, imwrite as review_imwrite

HUMAN_BOX_SOURCE = "human_box"
MIN_BOX_SIDE = 8                      # 框的最短边（像素）；更小几乎一定是误拖
MIN_MACHINE_BOX_SIDE = 20             # 机器候选框最短边下限（两点对角线框曾退化成 0–18px 细线）
MACHINE_CANDIDATE_SOURCE = "machine_box"    # 无提示候选来源：机器定位器
# 终审完成 = 人显式接受/否定/删除；needs_final_review / human_edit_requested 都只是机器草稿或待改
UNPROMPTED_FINAL_STATES = ("human_accepted", "no_lesion", "skip_unannotatable", "human_deleted")
# 只有机器草稿能被终审一键删除（人工已接受/否定或已删的不再动）
DELETABLE_DRAFT_STATES = ("machine_candidate", "needs_final_review", "human_edit_requested",
                          "human_box_ready")
PREDICTIONS_DIR = "_predictions"          # 与 infer._PRED_DIR 一致（core 内部常量，不引适配器）
UNPROMPTED_OPEN_STATES = ("machine_candidate", "needs_final_review", "human_edit_requested",
                          "human_box_ready")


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
            "n_unprompted_candidates": len(r.get("unprompted_candidates", [])),
            # 机器草稿待终审 与 人已接受 分开统计；未终审草稿不算人工完成
            "n_unprompted_needs_final_review": sum(
                1 for c in r.get("unprompted_candidates", [])
                if c.get("state") == "needs_final_review"),
            "n_unprompted_accepted": sum(
                1 for c in r.get("unprompted_candidates", []) if c.get("state") == "human_accepted"),
            "n_unprompted_reviewed": sum(
                1 for c in r.get("unprompted_candidates", [])
                if c.get("state") in UNPROMPTED_FINAL_STATES + ("human_edit_requested",)),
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
    img = review_imread(str(entry["clean_twin"]))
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


# ---------------------------------------------------------------------------
# 无医生提示图：机器候选 → 直接分割草稿 → 最后统一人工终审
# ---------------------------------------------------------------------------

def _candidate_image_path(report: dict, image) -> Path:
    """候选图必须在报告 source_dir 根目录内，且在报告列出的图里（白名单，阻止任意路径）。"""
    d = Path(report.get("source_dir", "")).resolve()
    if not d.is_dir():
        raise ValueError("报告的 source_dir 不存在")
    p = Path(str(image)).expanduser()
    if not p.is_absolute():
        p = d / p
    p = p.resolve()
    if p.parent != d:
        raise ValueError("候选图必须在输入文件夹根目录内（不接受 ref/ 或任意路径）")
    known = {p.name} | {Path(e.get("image", "")).name for e in report.get("roi", [])} | set(
        report.get("no_twin", [])) | {Path(e["image_a"]).name for e in report.get("pairs", [])} | {
        Path(e["image_b"]).name for e in report.get("pairs", [])}
    if p.name not in known:
        raise ValueError(f"候选图不在报告列出的图里: {p.name}")
    return p


def add_detector_candidates(report_path, candidates_path=None) -> dict:
    """把机器定位器对无提示图的 box 候选注入报告的 `unprompted_candidates`。

    默认从报告 root 同层 `candidates/<folder_dir>.json` 读（训练 worker 会写），
    也可显式给 candidates_path。每项 {id,image,box,score,source:"machine_box",
    state:"machine_candidate",candidate_mask_path?:...}。本接口**不做分割**。

    - image 必须属于报告 source_dir 根目录且是报告列出的图（白名单），box 走 _check_box；
    - 同一 image 重复运行幂等更新机器候选字段（box/score/source/detector），
      但**不得覆盖已有人工决定/分割结果**（终审/编辑请求/已分割的 state、human_box、
      history、segmented、json_path 原样保留）；
    - 报告保留 detector 元数据（模型/数据集/阈值）。
    """
    rp = Path(report_path)
    report = _read(rp)
    cp = Path(candidates_path) if candidates_path is not None else rp.parent.parent / "candidates" / (
        rp.parent.name + ".json")
    if not cp.is_file():
        raise FileNotFoundError(f"没有机器候选文件: {cp}（页面应提示'尚未生成机器候选'，不是报错）")
    doc = json.loads(cp.read_text(encoding="utf-8"))
    items = doc.get("candidates", doc) if isinstance(doc, dict) else doc
    if not isinstance(items, list):
        raise ValueError("候选文件结构非法：应为列表或含 candidates 列表的对象")
    detector = doc.get("detector") if isinstance(doc, dict) else None
    table = {c["id"]: c for c in report.get("unprompted_candidates", [])}
    added = updated = kept = 0
    for it in items:
        if not isinstance(it, dict):
            raise ValueError("候选必须是对象")
        p = _candidate_image_path(report, it.get("image"))
        img = review_imread(str(p))
        if img is None:
            raise ValueError(f"读不到候选图: {p.name}")
        h, w = img.shape[:2]
        box = _check_box(it.get("box"), w, h)
        cid = str(it.get("id") or f"cand_{p.stem}")
        score = float(it.get("score", 0.0))
        if cid in table:
            old = table[cid]
            if old["image"] != str(p):
                raise ValueError(f"候选 id {cid} 与旧记录的 image 不一致，请用新 id")
            old.update({"box": box, "score": score, "source": MACHINE_CANDIDATE_SOURCE})
            if "candidate_mask_path" in it:
                old["candidate_mask_path"] = it["candidate_mask_path"]
            protected = (old.get("state") in UNPROMPTED_FINAL_STATES
                         or old.get("state") in ("human_edit_requested", "human_box_ready")
                         or old.get("segmented"))
            if protected:
                kept += 1        # 人工决定/分割结果原样保留，只更新机器字段
            else:
                updated += 1
                old["state"] = "machine_candidate"
        else:
            table[cid] = {"id": cid, "image": str(p), "box": box, "score": score,
                          "source": MACHINE_CANDIDATE_SOURCE, "state": "machine_candidate",
                          "history": []}
            if it.get("candidate_mask_path"):
                table[cid]["candidate_mask_path"] = it["candidate_mask_path"]
            added += 1
    report["unprompted_candidates"] = [table[k] for k in sorted(table)]
    if detector is not None:
        report["detector"] = detector
    _write(rp, report)
    return {"n_added": added, "n_updated": updated, "n_human_decisions_kept": kept,
            "n_candidates": len(report["unprompted_candidates"]), "detector": detector}


def _candidate_by_id(report: dict, candidate_id) -> dict:
    c = next((c for c in report.get("unprompted_candidates", []) if c.get("id") == candidate_id),
             None)
    if c is None:
        raise ValueError("没有这条无提示候选（只按候选 id 匹配，不接受任意 image 路径）")
    return c


def unprompted_image(report: dict, candidate_id) -> str:
    """只按候选 id 返回图片路径（原始无十字图），越界/非法拒绝；供页面白名单取图。"""
    if not isinstance(candidate_id, str):
        raise ValueError("candidate_id 必须是字符串")
    c = _candidate_by_id(report, candidate_id)
    p = _candidate_image_path(report, c["image"])
    if not p.is_file():
        raise FileNotFoundError(f"候选图不存在: {p.name}")
    return str(p)


def _unprompted_summary(report: dict) -> dict:
    """无提示队列统计与队列状态。队列完成只以人终审为准：
    还有 machine_candidate（未分割）→ needs_segment；
    还有 needs_final_review / human_edit_requested（机器草稿/待改）→ needs_final_review；
    全部 human_accepted/no_lesion/skip_unannotatable → human_reviewed。
    绝不把未终审草稿说成人工完成；文件夹 report.status 保持孪生流程原状态。
    """
    cands = report.get("unprompted_candidates", [])
    counts = {}
    for c in cands:
        counts[c.get("state", "machine_candidate")] = counts.get(c.get("state", "machine_candidate"), 0) + 1
    if not cands:
        queue = "no_candidates"
    elif counts.get("machine_candidate"):
        queue = "needs_segment"
    elif counts.get("needs_final_review") or counts.get("human_edit_requested") \
            or counts.get("human_box_ready"):
        queue = "needs_final_review"
    else:
        queue = "human_reviewed"
    summary = {"n_candidates": len(cands), "by_state": counts, "queue_status": queue,
               "n_segmented": sum(1 for c in cands if c.get("segmented") or c.get("skipped"))}
    report["unprompted_summary"] = summary
    return summary


def review_unprompted(report_path, candidate_id, action, box=None, *, confirmed=False,
                      reviewer: str = "") -> dict:
    """对一条无提示候选做**最终统一人工审查**（按 candidate_id 匹配，不接受任意 image 路径）。

    机器框在 segment_unprompted 里已直接分割，本接口不再阻塞分割：
    - action="accept"：confirmed=True → state=human_accepted，记录 reviewed_at/reviewer，
      **不动几何**（不改 box/JSON）；允许已分割候选被接受（segmented 不阻止）。
    - action="edit_box"：新 box 走 _check_box → state=human_edit_requested；
      旧机器框（machine_box）与旧人工框进 history，**不自动覆盖已有人工改动/JSON**
      （不重跑分割，现有 json_path 留痕，等人改完后另行处理）。
    - action="no_lesion" / "skip_unannotatable"：显式人工否定，state=该动作；
      **不能标为 accepted/可训练**；JSON 不删除，仅记录状态。
    - action="retry"：回 machine_candidate 待重试（保留 history；已有 JSON 不覆盖）。
    - 旧 confirm_box 保留作可选人工退回工具：state=human_box_ready + human_box
      （source="human_box"），默认不阻塞分割；已分割候选也可改判 no_lesion。
    """
    if confirmed is not True:
        raise ValueError("必须显式确认（confirmed=True）才写入审核决定")
    actions = ("accept", "edit_box", "no_lesion", "skip_unannotatable", "retry", "confirm_box")
    if action not in actions:
        raise ValueError(f"action 必须是 {'/'.join(actions)}")
    rp = Path(report_path)
    report = _read(rp)
    c = _candidate_by_id(report, candidate_id)
    now = datetime.now().isoformat(timespec="seconds")
    record = {"action": action, "confirmed_at": now, "reviewer": reviewer or None}
    if c.get("state") in ("no_lesion", "skip_unannotatable") and action not in ("retry",):
        raise ValueError(f"该候选已判 {c['state']}，只能 retry 回待重试，不能直接改判")
    if action == "accept":
        c["state"] = "human_accepted"
        c["reviewed_at"] = now
        c["reviewer"] = reviewer or None
        c["machine_box"] = {"box": c["box"], "score": c.get("score"),
                            "source": MACHINE_CANDIDATE_SOURCE}
    elif action in ("edit_box", "confirm_box"):
        img = review_imread(str(c["image"]))
        if img is None:
            raise FileNotFoundError(f"读不到候选图: {c['image']}")
        h, w = img.shape[:2]
        new_box = _check_box(box if action == "edit_box" else c["box"], w, h)
        human = {"box": new_box, "source": HUMAN_BOX_SOURCE, "confirmed": True,
                 "confirmed_at": now, "reviewer": record["reviewer"], "image_size": [w, h]}
        if c.get("human_box"):
            human["history"] = (c["human_box"].get("history") or []) + [
                {k: c["human_box"][k] for k in ("box", "confirmed_at") if k in c["human_box"]}]
        c["machine_box"] = {"box": c["box"], "score": c.get("score"),
                            "source": MACHINE_CANDIDATE_SOURCE}
        c["human_box"] = human
        c["state"] = "human_edit_requested" if action == "edit_box" else "human_box_ready"
    elif action == "retry":
        c["state"] = "machine_candidate"     # 回待重试；已有 JSON 在重跑时跳过不覆盖
    else:                                    # no_lesion / skip_unannotatable
        c["state"] = action
        c["reviewed_at"] = now
        c["reviewer"] = reviewer or None
    c["history"] = (c.get("history") or []) + [record]
    _refresh_status(report)
    summary = _unprompted_summary(report)
    _write(rp, report)
    return {"id": candidate_id, "state": c["state"], "human_box": c.get("human_box"),
            "machine_box": c.get("machine_box"), "unprompted_summary": summary}


def delete_draft(report_path, candidate_id, *, reviewer: str = "", reason: str = "") -> dict:
    """终审一键删除**机器草稿**（按 candidate_id 匹配，不接受任意 image 路径）。

    2026-11-25 用户定稿：不再让机器预判非超声图，人看着不对直接删除草稿。
    删除 = 把候选的 JSON / _ai_original 基线 / _predictions 掩膜 PNG **移入**
    `<patient_dir>/_deleted_drafts_<YYYYMMDD>/` 隔离目录：可恢复、不物理删、
    **不删原图**，也不动人工已接受/已否定的标注。候选条目保留并记
    state=human_deleted、deleted_at、reviewer、reason 进 history。

    - 只处理机器草稿状态（machine_candidate/needs_final_review/human_edit_requested/
      human_box_ready）；human_accepted/no_lesion/skip_unannotatable/human_deleted 拒绝；
    - 幂等：已删除的候选不再移动任何文件；
    - human_deleted 算队列已处理，但**不算 human_accepted**（单独计数）。
    """
    rp = Path(report_path)
    report = _read(rp)
    c = _candidate_by_id(report, candidate_id)
    now = datetime.now()
    if c.get("state") == "human_deleted":
        return {"id": candidate_id, "state": "human_deleted", "already_deleted": True,
                "moved": [], "unprompted_summary": _unprompted_summary(report)}
    if c.get("state") not in DELETABLE_DRAFT_STATES:
        raise ValueError(f"state={c.get('state')} 不是机器草稿，不许一键删除"
                         "（人工已接受/否定或已删的标注不受影响）")
    image = Path(c["image"]).resolve()
    patient_dir = image.parent
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"候选图目录不存在: {patient_dir}")
    quarantine = patient_dir / f"_deleted_drafts_{now.strftime('%Y%m%d')}"
    moved = []

    def move_one(path: Path):
        if not path.is_file():
            return
        if not quarantine.exists():
            quarantine.mkdir()
        target = quarantine / path.name
        n = 1
        while target.exists():                 # 不覆盖隔离目录里已有的历史草稿
            target = quarantine / f"{path.stem}.{n}{path.suffix}"
            n += 1
        shutil.move(str(path), str(target))
        moved.append({"from": str(path), "to": str(target)})

    jp = c.get("json_path") or str(image.with_suffix(".json"))
    stem = Path(jp).stem
    move_one(Path(jp))                                      # 当前草稿 JSON（可能是人工改过的草稿）
    move_one(patient_dir / labelme_io.AI_BASELINE_DIR / f"{stem}.json")
    pred_dir = patient_dir / PREDICTIONS_DIR
    for p in sorted(pred_dir.glob(f"{stem}*.png")):         # _lesion0/_mask 等同 stem 掩膜
        move_one(p)
    c["state"] = "human_deleted"
    c["deleted_at"] = now.isoformat(timespec="seconds")
    c["reviewer"] = reviewer or None
    c["history"] = (c.get("history") or []) + [
        {"action": "delete_draft", "confirmed_at": c["deleted_at"],
         "reviewer": c["reviewer"], "reason": reason or None,
         "moved": moved, "original_image": str(image)}]
    summary = _unprompted_summary(report)
    report["n_needs_review"] = len(report.get("needs_review", []))
    _write(rp, report)
    return {"id": candidate_id, "state": "human_deleted", "already_deleted": False,
            "moved": moved, "unprompted_summary": summary}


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


def _segment_unprompted(d: Path, item: dict, box, label: str, report: dict) -> None:
    """分割一条无提示候选：target=item["image"]（原始无十字图），box=item["box"]（机器框，
    来源 machine_box）。无需 human_box、无需逐张确认。写入保护与既有 JSON 跳过同 _segment_one。
    成功后 state=needs_final_review（机器草稿，待人终审），segment_result/json_path 留痕。"""
    try:
        r = preannotate(d, lesions=[{"label": label, "box": box}],
                        image=item["image"], require_reference=False)
    except FileExistsError:
        # 已有 JSON（可能含人工修正）：不覆盖；状态转待终审，人决定接受/否定
        item["skipped"] = "already_annotated"
        item["json_path"] = str(Path(item["image"]).with_suffix(".json"))
        item["state"] = "needs_final_review"
        return
    except (ValueError, FileNotFoundError, IOError) as exc:
        report.setdefault("needs_review", []).append(
            {"candidate": item["id"], "image": item["image"],
             "reasons": [f"unprompted_segmentation_failed:{exc}"]})
        return
    item["segment_result"] = {"status": r["status"], "backend": r["backend"],
                              "n_shapes": r["n_shapes"]}
    if r["status"] in ("empty_mask", "partial"):
        report.setdefault("needs_review", []).append(
            {"candidate": item["id"], "image": item["image"],
             "reasons": [f"unprompted_segmentation_{r['status']}"]})
    if r.get("json_path"):
        item["segmented"] = True
        item["json_path"] = r["json_path"]
        item["state"] = "needs_final_review"


def segment_two_marks(report_path, label: str, *, checkpoint, allow_external_write: bool = False,
                      output_dir=None) -> dict:
    """两标记改机器出框（2026-11-24 规则 §3F）：endpoints 只作位置提示，
    由 localizer.predict_candidates 出 machine_box → MedSAM2 直接分割草稿。

    - **严禁两点对角线组框、严禁按固定比例把测量线扩成框**：框只能来自定位模型；
      端点仅用作候选排序参考（到测量线中点最近者优先），以及报告 roi 的超声区约束。
    - 成功 → state=needs_final_review（机器草稿待终审），machine_box 与后来的
      human_box（可选人工退回 save_human_box）分开留痕，segment_result/json_path 记录；
    - 最短边 <20px 的退化候选框跳过；机器无候选 → needs_review（**不算无病灶**）；
    - 已有 JSON 一律不覆盖（skipped=already_annotated）；写保护同 segment_ready；
      幂等：已 needs_final_review/已分割/已跳过的条目不重复 attempt。
    """
    if not label:
        raise ValueError("segment 需要显式给 label（mass/cystic/mixed）")
    if not checkpoint:
        raise ValueError("两标记机器出框必须显式给定位器 checkpoint")
    rp = Path(report_path)
    report = _read(rp)
    d = Path(report.get("source_dir", "")).resolve()
    if not d.is_dir():
        raise FileNotFoundError("报告里的 source_dir 不存在，无法落分割结果")
    if not allow_external_write and not folder_pipeline._inside_patients_root(d):
        raise ValueError("segment 会往输入文件夹写 JSON 与中间目录，而它不在 data/patients/ 脱敏目录内；"
                         "确认可写请传 allow_external_write=True")
    from . import localizer

    todo = [t for t in report.get("two_marks_pending", [])
            if t.get("state") not in UNPROMPTED_FINAL_STATES + ("needs_final_review",)
            and not t.get("segmented") and not t.get("skipped")]
    n_no_candidate = 0
    for t in todo:
        target = t["clean_twin"]
        names = [t.get("measured"), target]
        roi = next((e.get("roi") for e in report.get("roi", [])
                    if e.get("image") == Path(target).name), None)
        try:
            cands = localizer.predict_candidates(target, checkpoint, roi=roi)
        except (FileNotFoundError, ValueError, OSError) as exc:
            report.setdefault("needs_review", []).append(
                {"pair": names, "reasons": [f"two_marks_localizer_failed:{exc}"]})
            continue
        # 端点只作提示：按到测量线中点的距离排序候选；框本身完全由模型给出
        ends = t.get("endpoints") or []
        if ends:
            cx = sum(p[0] for p in ends) / len(ends)
            cy = sum(p[1] for p in ends) / len(ends)
            cands = sorted(cands, key=lambda c: (((c["box"][0] + c["box"][2]) / 2 - cx) ** 2
                                                 + ((c["box"][1] + c["box"][3]) / 2 - cy) ** 2))
        chosen = next((c for c in cands
                       if min(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1])
                       >= MIN_MACHINE_BOX_SIDE), None)
        if chosen is None:
            # 机器无候选 ≠ 无病灶：留痕转人工，不产草稿
            t["state"] = "needs_review"
            report.setdefault("needs_review", []).append(
                {"pair": names, "reasons": ["two_marks_no_localizer_candidate"]})
            n_no_candidate += 1
            continue
        t["machine_box"] = {"box": chosen["box"], "score": chosen.get("score"),
                            "source": MACHINE_CANDIDATE_SOURCE,
                            "checkpoint": Path(checkpoint).name,
                            "threshold": chosen.get("threshold"),
                            "n_candidates": len(cands)}
        try:
            r = preannotate(d, lesions=[{"label": label, "box": chosen["box"]}],
                            image=target, require_reference=False, output_dir=output_dir)
        except FileExistsError:
            t["skipped"] = "already_annotated"
            t["json_path"] = str(Path(target).with_suffix(".json"))
            t["state"] = "needs_final_review"
            continue
        except (ValueError, FileNotFoundError, IOError) as exc:
            report.setdefault("needs_review", []).append(
                {"pair": names, "reasons": [f"two_marks_segmentation_failed:{exc}"]})
            continue
        t["segment_result"] = {"status": r["status"], "backend": r["backend"],
                               "n_shapes": r["n_shapes"]}
        if r["status"] in ("empty_mask", "partial"):
            report.setdefault("needs_review", []).append(
                {"pair": names, "reasons": [f"two_marks_segmentation_{r['status']}"]})
        if r.get("json_path"):
            t["segmented"] = True
            t["json_path"] = r["json_path"]
            t["state"] = "needs_final_review"
    report["n_needs_review"] = len(report.get("needs_review", []))
    _write(rp, report)
    return {"n_attempted": len(todo),
            "n_segmented": sum(1 for t in todo if t.get("segmented")),
            "n_skipped_existing": sum(1 for t in todo if t.get("skipped")),
            "n_no_candidate": n_no_candidate,
            "n_needs_review": len(report.get("needs_review", []))}


def segment_unprompted(report_path, label: str, *, allow_external_write: bool = False,
                       output_dir=None) -> dict:
    """**主入口**：对所有 state=machine_candidate 的无提示候选，直接用机器框
    （item["box"]，来源 machine_box）在 item["image"] 上 preannotate 生成分割草稿。

    不逐张确认机器框位置；人只在最后统一审查（review_unprompted）。
    - 无需 human_box；成功后 state=needs_final_review，segment_result/json_path 留痕；
      机器 mask 候选路径（candidate_mask_path）保留供终审比对；
    - source_dir 写保护同 segment_ready；已有 JSON 一律不覆盖（记 skipped=already_annotated）；
    - 失败进 needs_review（state 保持 machine_candidate，可 retry 重跑）；
    - 幂等：已分割/已跳过的候选不重复 attempt，不覆盖已有结果；
    - 未终审草稿不算人工完成：返回的 unprompted_summary.queue_status 只反映真实进度。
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
    todo = [c for c in report.get("unprompted_candidates", [])
            if c.get("state") == "machine_candidate" and not c.get("segmented")]
    # 同一张图可能有多个机器候选：必须合并成一次多病灶 preannotate，不能由
    # “已有 JSON 不覆盖”把第二个候选静默丢掉。
    groups = {}
    for c in todo:
        groups.setdefault(c["image"], []).append(c)
    for image, items in groups.items():
        existing = Path(image).with_suffix(".json").exists()
        if existing:
            for c in items:
                c["skipped"] = "already_annotated"
                c["json_path"] = str(Path(image).with_suffix(".json"))
                c["state"] = "needs_final_review"
            continue
        try:
            r = preannotate(d, lesions=[{"label": label, "box": c["box"]} for c in items],
                            image=image, require_reference=False, output_dir=output_dir)
        except (ValueError, FileNotFoundError, IOError) as exc:
            for c in items:
                report.setdefault("needs_review", []).append(
                    {"candidate": c["id"], "image": image,
                     "reasons": [f"unprompted_segmentation_failed:{exc}"]})
            continue
        for c in items:
            c["segment_result"] = {"status": r["status"], "backend": r["backend"],
                                   "n_shapes": r["n_shapes"]}
        for i in r.get("empty_lesions", []):
            report.setdefault("needs_review", []).append(
                {"candidate": items[i]["id"], "image": image,
                 "reasons": [f"unprompted_segmentation_{r['status']}"]})
        if r.get("json_path"):
            for c in items:
                c["segmented"] = True
                c["json_path"] = r["json_path"]
                c["state"] = "needs_final_review"
    summary = _unprompted_summary(report)
    report["n_needs_review"] = len(report.get("needs_review", []))
    _write(rp, report)
    return {"n_attempted": len(todo),
            "n_segmented": sum(1 for c in todo if c.get("segmented")),
            "n_skipped_existing": sum(1 for c in todo if c.get("skipped")),
            "n_failed": sum(1 for c in todo
                            if not c.get("segmented") and not c.get("skipped")),
            "unprompted_summary": summary}


def segment_ready(report_path, label: str, *, allow_external_write: bool = False) -> dict:
    """对就绪项分割：未分割的四标记草稿 + 已确认人拉框的两标记 + 已确认的无提示候选。

    label 必填（mass/cystic/mixed）；分割落在输入文件夹（report.source_dir），
    保护规则与 folder_pipeline.run_folder 一致。已有 JSON 不覆盖。返回统计。
    无提示候选只有在人工确认（human_box_ready）后才进 todoU；no_lesion /
    skip_unannotatable 永不分。未审核的 machine_candidate 不得算作完成。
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
    todoU = [x for x in report.get("unprompted_candidates", [])
             if x.get("state") in ("human_box_ready", "human_edit_requested") and x.get("human_box")
             and not x.get("segmented") and not x.get("skipped")]
    for x in todo4:
        _segment_one(d, x, x["box"], label, report)
    for x in todo2:
        _segment_one(d, x, x["human_box"]["box"], label, report)
    for x in todoU:
        _segment_unprompted(d, x, x["human_box"]["box"], label, report)
    all_items = report.get("four_marks_drafts", []) + report.get("two_marks_pending", [])
    done = all(x.get("segmented") or x.get("skipped") for x in report.get("four_marks_drafts", [])) and \
        all(x.get("segmented") or x.get("skipped") or not x.get("human_box")
            for x in report.get("two_marks_pending", []))
    waiting = [t for t in report.get("two_marks_pending", []) if not t.get("human_box")]
    cands = report.get("unprompted_candidates", [])
    # 无提示队列进度统一由 _unprompted_summary 给出：未终审草稿绝不算人工完成
    summary = _unprompted_summary(report)
    if len(report.get("needs_review", [])) > n_before:
        report["status"] = "needs_review"
    elif waiting:
        report["status"] = "two_marks_pending"
    elif done and all_items:
        report["status"] = "completed"
    report["n_needs_review"] = len(report.get("needs_review", []))
    _write(rp, report)
    return {"n_attempted": len(todo4) + len(todo2) + len(todoU),
            "n_segmented": sum(1 for x in todo4 + todo2 + todoU if x.get("segmented")),
            "n_skipped_existing": sum(1 for x in todo4 + todo2 + todoU if x.get("skipped")),
            "n_waiting_box": len(waiting),
            "n_unprompted_pending": summary["by_state"].get("machine_candidate", 0),
            "n_unprompted_open": summary["by_state"].get("needs_final_review", 0)
            + summary["by_state"].get("human_edit_requested", 0),
            "status": report["status"],
            "unprompted_summary": summary}
