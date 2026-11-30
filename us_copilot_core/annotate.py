"""预标注主链编排：推理 → 逐病灶取轮廓 → 写入前校验 → 原子保存 + AI 基线。

CLI 与 MCP 共用这一个入口，适配器只做参数解析与结果呈现。
一帧多病灶 = 多个 shape：每个病灶一个 box、一个 label、一个独立 polygon，
相连病灶也各画各的（规范 §3.3）。
"""
from pathlib import Path

import cv2

from . import infer, labelme_io
from . import report as report_mod


from .review_image_io import imread as review_imread, imwrite as review_imwrite

class NoReferenceError(ValueError):
    """患者无参照图（n_ref=0）：按 Skill 前置检查必须停手问人，不能盲标。"""


def _resolve_image(patient_dir: Path, image: str | Path) -> Path:
    p = Path(image).expanduser()
    candidates = [p] if p.is_absolute() else [Path.cwd() / p, patient_dir / p]
    for c in candidates:
        c = c.resolve()
        if c.is_file():
            if not c.is_relative_to(patient_dir):
                raise ValueError(f"图像不在患者目录内: {image}")
            return c
    raise FileNotFoundError(f"找不到图像: {image}")


def _check_box(box, w: int, h: int, idx: int) -> tuple[float, float, float, float]:
    """box 必须是原图像素坐标且落在画布内：越界框会让 SAM2 出空掩膜，宁可提前报错。"""
    if box is None or len(box) != 4:
        raise ValueError(f"lesions[{idx}].box 必须是 [x1,y1,x2,y2] 四个数: {box!r}")
    x1, y1, x2, y2 = (float(v) for v in box)
    if not (x1 < x2 and y1 < y2):
        raise ValueError(f"lesions[{idx}].box 需满足 x1<x2 且 y1<y2: {box!r}")
    if not (0 <= x1 and x2 <= w and 0 <= y1 and y2 <= h):
        raise ValueError(f"lesions[{idx}].box 超出图像范围 {w}x{h}（需原图像素坐标）: {box!r}")
    return x1, y1, x2, y2


def _check_lesions(lesions) -> list[dict]:
    if not isinstance(lesions, (list, tuple)) or not lesions:
        raise ValueError("lesions 不能为空：每个病灶给 {label, box}，label 取自 "
                         f"{list(labelme_io.LABELS)}")
    out = []
    for i, les in enumerate(lesions):
        if not isinstance(les, dict) or "label" not in les:
            raise ValueError(f"lesions[{i}] 必须是含 label 的对象: {les!r}")
        out.append({"label": les["label"], "box": les.get("box")})
    bad = labelme_io.check_labels([l["label"] for l in out])
    if bad:
        raise ValueError("；".join(bad) + "。label 必须显式给出，不提供缺省值")
    return out


def preannotate(patient_dir: str | Path, lesions: list[dict],
                image: str | Path | None = None, overwrite: bool = False,
                require_reference: bool = True, output_dir: str | Path | None = None) -> dict:
    """对单帧做预标注并落成 labelme JSON。

    lesions：[{"label": "mass", "box": [x1,y1,x2,y2]}, ...]，一个元素一个病灶。
    box 为报告 caliper 框，原图像素坐标；medsam2 后端必须给，stub 可省（仅链路验证）。
    image 缺省 = 报告参照帧（ref/ 下第一张），不会扫全部未标注图。
    require_reference=False 且显式传 image 时跳过"无参照图"检查：
    folder_pipeline 的输入文件夹（PDF+散图）可能没有 ref/，但分割目标
    （孪生帧）已经由配对环节给出，不适用参照图门禁；默认行为不变。

    返回 {status, image, json_path, n_shapes, backend, lesions: [...], empty_lesions: [...]}：
    - saved：所有病灶都出了轮廓；
    - partial：部分病灶没分出轮廓，已写其余的，empty_lesions 列出缺哪些（人需补画）；
    - empty_mask：全部没分出轮廓，不写 JSON。
    """
    d = Path(patient_dir).resolve()
    backend = infer.get_backend()
    rep = report_mod.read_report(d)
    if not rep["ref_images"]:
        if image is None or require_reference:
            raise NoReferenceError(f"{d.name} 无参照图（n_ref=0）。先确认报告标注形式，不要盲标。")
    lesions = _check_lesions(lesions)
    target = _resolve_image(d, image) if image else Path(rep["ref_images"][0])
    # 可选输出工作区：原图保持只读，机器 JSON/基线/掩膜均写到 output_dir 同名镜像。
    out_d = Path(output_dir).resolve() if output_dir is not None else d
    out_d.mkdir(parents=True, exist_ok=True)
    relative_image = target.relative_to(d) if target.is_relative_to(d) else Path(target.name)
    out_json = out_d / relative_image.with_suffix(".json")
    if out_json.exists() and not overwrite:
        raise FileExistsError(f"{out_json} 已存在（可能含人工修正）；确认覆盖请传 overwrite=True")

    img = review_imread(str(target))
    if img is None:
        raise FileNotFoundError(f"读不到图像: {target}")
    h, w = img.shape[:2]
    if backend == "medsam2" and any(l["box"] is None for l in lesions):
        raise ValueError("medsam2 后端每个病灶都需要 box=[x1,y1,x2,y2]"
                         "（从报告 caliper 读出，原图像素坐标）")
    boxes = [None if l["box"] is None else _check_box(l["box"], w, h, i)
             for i, l in enumerate(lesions)]

    mask_paths = infer.predict_lesions(target, out_d, boxes)
    polygons, labels, report_items, empty = [], [], [], []
    for i, (les, box, mp) in enumerate(zip(lesions, boxes, mask_paths)):
        m = review_imread(mp, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise IOError(f"读不到掩膜: {mp}")
        poly, n_dropped = labelme_io.mask_to_polygon(m)
        item = {"label": les["label"], "box": list(box) if box else None, "mask_path": mp,
                "has_polygon": poly is not None, "n_fragments_dropped": n_dropped}
        if poly is not None:
            # P6 抽稀固化到分割出口：等弧长重采样到约 20 点，主 JSON 与
            # _ai_original 由 save_annotation 同步写同一份顶点，账本不多记假修正。
            item["n_points_raw"] = len(poly)
            poly = labelme_io.simplify_polygon(poly)
            item["n_points"] = len(poly)
        report_items.append(item)
        if poly is None:
            empty.append(i)
            continue
        polygons.append(poly)
        labels.append(les["label"])

    result = {"image": str(target), "backend": backend, "n_shapes": len(polygons),
              "lesions": report_items, "empty_lesions": empty}
    if not polygons:
        return {**result, "status": "empty_mask", "json_path": None}
    if output_dir is None:
        json_path = labelme_io.save_annotation(
            out_d, out_d / relative_image, polygons, labels=labels, overwrite=overwrite,
            ai_baseline=True, allowed_labels=labelme_io.LABELS)
    else:
        # 工作区输出：读取原图校验，但 JSON 与 _ai_original 只写 output_dir。
        import json as _json
        doc = {"version": "5.0.1", "flags": {},
               "shapes": [{"label": lb, "points": p, "shape_type": "polygon",
                           "group_id": None, "flags": {}} for lb, p in zip(labels, polygons)],
               "imagePath": target.name, "imageData": None, "imageHeight": h, "imageWidth": w}
        errors = labelme_io.validate_labelme(doc)
        if errors:
            raise ValueError("labelme 校验未通过，未写盘：" + "；".join(errors))
        text = _json.dumps(doc, ensure_ascii=False, indent=2)
        labelme_io.atomic_write_text(out_json, text)
        baseline = out_d / labelme_io.AI_BASELINE_DIR
        baseline.mkdir(exist_ok=True)
        labelme_io.atomic_write_text(baseline / out_json.name, text)
        json_path = str(out_json)
    return {**result, "status": "saved" if not empty else "partial", "json_path": json_path}


def suggest_frames(patient_dir: str | Path, ref_image: str | Path | None = None,
                   box=None, top_k: int | None = None, group_id: str | None = None) -> dict:
    """路线 B：用参照帧上的病灶当模板，给患者其余帧按相似度排序（排序辅助，不写任何文件）。

    box 缺省 = ref-review 人工选图、确认 ROI 和每组四点后的候选框（box_source 为 caliper
    或 human_corrected）。未完成复核会停止；多组必须明确 group_id（如 G1），不能默认取第一组。
    人工显式 box 的旧路径不依赖自动检测配置（box_source 为 given）。
    返回 retrieval.rank_report 的汇总，外加 ref_image/box/box_source。
    ``distinct=False`` 表示整体分数近乎平坦，排序没有参考价值，调用方应如实告知并让人逐帧翻。
    高分只表示"外观与参照病灶相似"，不等于有病灶；低分也不等于没有病灶（换了切面会低）。
    """
    from . import reference, retrieval

    d = Path(patient_dir).resolve()
    entry = None
    if box is None:
        ref, entry = reference.confirmed_reference(d, ref_image)
    else:
        if group_id is not None:
            raise ValueError("显式 box 与 group_id 不能混用")
        refs = report_mod.read_report(d)["ref_images"]
        if not refs:
            raise NoReferenceError(f"{d.name} 无参照图（n_ref=0）：没有可当模板的病灶帧。")
        ref = _resolve_image(d, ref_image) if ref_image else Path(refs[0])
    img = review_imread(str(ref))
    if img is None:
        raise IOError(f"读图失败: {ref}")
    h, w = img.shape[:2]
    if box is not None:
        x1, y1, x2, y2 = _check_box(box, w, h, 0)
        source, n_cross = "given", None
    else:
        groups = entry["groups"]
        if group_id is None and len(groups) != 1:
            raise ValueError("该参照图有多组测量，请明确 group_id（例如 G1），不默认合并或取首组")
        chosen = next((g for g in groups if g["id"] == group_id), None) if group_id else groups[0]
        if chosen is None:
            raise ValueError(f"没有已确认的测量组 {group_id}")
        x1, y1, x2, y2 = _check_box(chosen["box"], w, h, 0)
        group_id = chosen["id"]
        source = "caliper" if entry["point_source"] == "machine" else "human_corrected"
        n_cross = len(chosen["points"])
    tpl = retrieval.build_template(ref, box=(x1, y1, x2, y2))
    rows = retrieval.rank_frames(d, tpl, ref_names={ref.name})
    rep = retrieval.rank_report(rows, top_k=top_k or retrieval.DEFAULT_TOP_K)
    return {**rep, "ref_image": str(ref), "box": [x1, y1, x2, y2],
            "box_source": source, "n_crosses": n_cross, "group_id": group_id,
            "box_confirmed": entry is not None or box is not None}
