"""本机千问对 10 张已标超声图做点位探针。不训练、不分割、不改患者目录。

整图与超声区域的 2 倍放大各问一次。提示不包含标记数量。
模型文本未经复核，不是人工真值，也不进入自动通过。
使用 .venv-vlm/bin/python 执行；导入本模块不会加载模型。
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "vlm_local_runtime", ROOT / "scripts" / "vlm_local.py")
_vlm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vlm)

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
SCORE_PATH = ROOT / "data/_qc/caliper_point_score/run_20261104_204915/score.json"
TOLERANCE_PX = 15
DEDUPE_PX = 15
ZOOM_SCALE = 2
MAX_TOKENS = 192
EXAMPLE_GRID = (120, 340)

# Qwen3-VL 的定位输出是 0–1000 相对网格，不是像素。见官方说明：
# 输出后用 x / 1000 * 宽、y / 1000 * 高映回该视图的像素。
PROMPT_ID = "geometry-v1"
PROMPT_BODY = (
    "寻找人工叠加的测量标志。标志可以是叉号或加号，白色或青色，中心可以断开或偏暗，同一组里两种可以同时出现。"
    "这些标志的相对位置比较规则，落在一个矩形或平行四边形的角上，或者落在它各边的中点上。"
    "不要把病灶、组织边界、字母、数字、商标或彩色多普勒当成标志。"
    "个数不要假设。看清几个就写几个，看不清的不要编，也不要为了凑成完整图形去补点。确实没有就写空列表。"
    "把这张图看成 1000 乘 1000 的网格来写坐标，不要写像素。原点在左上角，横坐标向右，纵坐标向下。"
    "只返回 JSON，不要其它文字，也不要 Markdown。键名是 points。"
    "points 是列表，每个元素是两个整数，先横坐标后纵坐标，不要再套一层列表。"
    "格式示范不要照抄数字：{{\"points\":[[120,340]]}}。"
)
PROMPT_RETRY = (
    "上一条不是合法 JSON。只返回 points 这一个键，坐标用 0 到 1000 的网格，不要写像素。"
    "每个标记是两个整数，先横坐标后纵坐标，不要再套一层。确实没有才写空列表。"
    "不要其它文字，也不要照抄示范数字：{{\"points\":[[120,340]]}}。"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_patient_image(root: Path, key: str) -> Path:
    """只接受患者目录内的图像。不导入 reference，避免千问环境缺少 pymupdf。"""
    pid, rel = key.split("/", 1)
    root_r = root.resolve()
    if not pid or Path(pid).name != pid or pid in (".", ".."):
        raise ValueError("pid 必须是患者目录名")
    patient = (root_r / pid).resolve()
    if not patient.is_relative_to(root_r) or patient == root_r or not patient.is_dir():
        raise ValueError("患者目录不存在或越界")
    path = (patient / rel).resolve()
    if not path.is_relative_to(patient) or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("只能使用本患者目录内的图像")
    if not path.is_file():
        raise FileNotFoundError(f"找不到图像: {path.name}")
    return path


def match_points(human, detected, tolerance: float = TOLERANCE_PX) -> dict:
    """与 manual_truth.match_points 相同的一对一配对。本文件自带一份，供千问环境使用。"""
    if tolerance < 0:
        raise ValueError("tolerance 不能为负")
    pairs = []
    for i, one in enumerate(human):
        for j, other in enumerate(detected):
            dist = math.hypot(float(one[0]) - float(other[0]), float(one[1]) - float(other[1]))
            if dist <= tolerance:
                pairs.append((dist, i, j))
    pairs.sort()
    used_h, used_d, matches = set(), set(), []
    for dist, i, j in pairs:
        if i in used_h or j in used_d:
            continue
        used_h.add(i)
        used_d.add(j)
        matches.append({"human_index": i, "detected_index": j, "distance_px": round(dist, 2)})
    return {"matches": matches,
            "missed": [i for i in range(len(human)) if i not in used_h],
            "extra": [j for j in range(len(detected)) if j not in used_d]}


def prompt_for(view: str, width: int, height: int) -> str:
    """宽高只用于确认视图存在；提示本身不写像素尺寸，避免和 0–1000 网格冲突。"""
    if width <= 1 or height <= 1:
        raise ValueError("图像尺寸非法")
    if view == "full":
        return "这是一张完整超声图。" + PROMPT_BODY
    if view == "zoom":
        return ("这是超声图一块区域的 2 倍最近邻放大，不是原图。"
                "网格相对这张放大图，不要换算回原图。" + PROMPT_BODY)
    raise ValueError("view 只能是 full 或 zoom")


def extract_json_object(text: str) -> dict | None:
    """取第一个花括号对象。非法 JSON 返回 None，不尝试补键。"""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escaped = False
    for index, char in enumerate(text[start:], start):
        if in_str:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_str = False
            continue
        if char == '"':
            in_str = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start:index + 1])
                except json.JSONDecodeError:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def _pair(item) -> list[int] | None:
    if not isinstance(item, (list, tuple)) or len(item) != 2:
        return None
    out = []
    for value in item:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        if not math.isfinite(number):
            return None
        out.append(int(round(number)))
    return out


def _pairs_from_list(raw) -> tuple[list, int]:
    """接受 [[x,y],...]；若多套了一层 [ [[x,y],...] ] 则拆开。"""
    items = raw
    if (len(raw) == 1 and isinstance(raw[0], list) and raw[0]
            and isinstance(raw[0][0], (list, tuple))):
        items = raw[0]
    points = []
    invalid = 0
    for item in items:
        pair = _pair(item)
        if pair is None:
            invalid += 1
            continue
        points.append(pair)
    return points, invalid


def parse_points(text: str) -> dict:
    """只接受 {"points":[[x,y],...]}。这里的数还是模型网格，不检查像素范围。"""
    parsed = _vlm.parse_json_reply(text)
    if parsed is None:
        parsed = extract_json_object(text or "")
    if not isinstance(parsed, dict) or "points" not in parsed:
        return {"ok": False, "points": [], "n_invalid": 0, "reason": "unparsed"}
    raw = parsed["points"]
    if not isinstance(raw, list):
        return {"ok": False, "points": [], "n_invalid": 0, "reason": "points_not_list"}
    points, invalid = _pairs_from_list(raw)
    return {"ok": True, "points": points, "n_invalid": invalid, "reason": None}


def drop_example(points) -> tuple[list, int]:
    """提示里的 [[120,340]] 只是格式示范。模型原样抄出时不计入点。"""
    kept = []
    dropped = 0
    for point in points:
        if (int(point[0]), int(point[1])) == EXAMPLE_GRID:
            dropped += 1
            continue
        kept.append([int(point[0]), int(point[1])])
    return kept, dropped


def grid_to_pixels(points, width: int, height: int) -> dict:
    """Qwen3-VL 的 0–1000 网格映到该视图像素。1000 落在右/下边缘时收到最后一像素。"""
    if width <= 0 or height <= 0:
        raise ValueError("图像尺寸非法")
    converted = []
    invalid = 0
    for x, y in points:
        if not (0 <= x <= 1000 and 0 <= y <= 1000):
            invalid += 1
            continue
        px = min(width - 1, int(round(x / 1000 * width)))
        py = min(height - 1, int(round(y / 1000 * height)))
        converted.append([px, py])
    return {"points": converted, "n_invalid": invalid}


def dedupe_points(points, radius: float = DEDUPE_PX) -> tuple[list, int]:
    """近距离重复只留先出现的那个。半径是事先定的，不按结果调整。"""
    if radius < 0:
        raise ValueError("去重半径不能为负")
    kept = []
    dropped = 0
    for point in points:
        if any(math.hypot(point[0] - old[0], point[1] - old[1]) <= radius for old in kept):
            dropped += 1
            continue
        kept.append([int(point[0]), int(point[1])])
    return kept, dropped


def make_zoom(image, roi, scale: int = ZOOM_SCALE):
    """裁超声区域并整数倍最近邻放大。调用方负责把放大图坐标除以 scale 映回原图。"""
    if scale != ZOOM_SCALE:
        raise ValueError("放大倍数固定为 2")
    width, height = image.size
    x1, y1, x2, y2 = (int(v) for v in roi)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("放大区域超出原图")
    from PIL import Image
    crop = image.crop((x1, y1, x2, y2))
    zoom = crop.resize((crop.size[0] * scale, crop.size[1] * scale), Image.Resampling.NEAREST)
    return zoom, {"origin": [x1, y1], "scale": scale, "size": list(zoom.size)}


def map_zoom_points(points, origin, scale: int, width: int, height: int) -> dict:
    """放大图像素除以 scale，加回裁剪原点。映出原图的点单独计数。"""
    if scale != ZOOM_SCALE:
        raise ValueError("放大倍数固定为 2")
    mapped = []
    invalid = 0
    ox, oy = origin
    for x, y in points:
        px = int(round(ox + x / scale))
        py = int(round(oy + y / scale))
        if 0 <= px < width and 0 <= py < height:
            mapped.append([px, py])
        else:
            invalid += 1
    return {"points": mapped, "n_invalid": invalid}


def count_match(human, detected) -> dict:
    paired = match_points(human, detected, TOLERANCE_PX)
    return {"n_detected": len(detected), "n_matched": len(paired["matches"]),
            "n_missed": len(paired["missed"]), "n_extra": len(paired["extra"]),
            "matches": paired["matches"], "missed": paired["missed"],
            "extra": paired["extra"]}


def _blank_counts():
    return {"n_detected": None, "n_matched": None, "n_missed": None, "n_extra": None}


def summarize(records, rule_by_key) -> dict:
    rows = []
    totals = {name: {"n_detected": 0, "n_matched": 0, "n_missed": 0, "n_extra": 0,
                     "n_unparsed": 0} for name in ("rule", "full", "zoom", "union")}
    for record in records:
        human = record["human_points"]
        rule = rule_by_key[record["key"]]
        views = {}
        usable = []
        for name in ("full", "zoom"):
            view = record["views"][name]
            if not view["parsed"]:
                views[name] = {**_blank_counts(), "parsed": False, "points": []}
                totals[name]["n_unparsed"] += 1
                continue
            counts = count_match(human, view["points"])
            views[name] = {**counts, "parsed": True, "points": view["points"]}
            usable.append(view["points"])
            for field in ("n_detected", "n_matched", "n_missed", "n_extra"):
                totals[name][field] += counts[field]
        if usable:
            merged, dropped = dedupe_points([point for group in usable for point in group])
            counts = count_match(human, merged)
            views["union"] = {**counts, "parsed": True, "points": merged,
                              "n_collapsed": dropped, "partial_parse": len(usable) == 1}
            for field in ("n_detected", "n_matched", "n_missed", "n_extra"):
                totals["union"][field] += counts[field]
        else:
            views["union"] = {**_blank_counts(), "parsed": False, "points": []}
            totals["union"]["n_unparsed"] += 1
        for field in ("n_detected", "n_matched", "n_missed", "n_extra"):
            totals["rule"][field] += rule[field]
        rows.append({"key": record["key"], "n_human": len(human), "rule": rule,
                     "full": views["full"], "zoom": views["zoom"], "union": views["union"]})
    return {"status": "unreviewed", "is_ground_truth": False,
            "tolerance_px": TOLERANCE_PX, "dedupe_px": DEDUPE_PX,
            "zoom_scale": ZOOM_SCALE, "images": rows, "totals": totals,
            "note": "逐张点数。模型坐标按 Qwen3-VL 的 0–1000 网格乘以该视图宽高得到像素，"
                    "放大图再除以 2 加回裁剪原点。容差 15 像素、去重 15 像素、放大 2 倍都是事先定的。"
                    "合并只是两路输出放在一起，不是已选策略。不能外推成准确率。"}


def _rule_index(score_doc) -> dict:
    return {row["key"]: {"n_detected": row["n_detected"], "n_matched": row["n_matched"],
                         "n_missed": row["n_missed"], "n_extra": row["n_extra"],
                         "roi": row["roi"]} for row in score_doc["images"]}


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _ask(generate, model, processor, apply_chat_template, image, prompt, mx):
    formatted = apply_chat_template(processor, model.config, prompt, num_images=1)
    started = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        result = generate(
            model, processor, formatted, image=image,
            max_tokens=MAX_TOKENS, temperature=0.0, verbose=False,
        )
    text = result.text if hasattr(result, "text") else str(result)
    peak = round(mx.get_peak_memory() / 1e9, 3)
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return {"output_text": text, "generation_seconds": round(time.perf_counter() - started, 3),
            "peak_mlx_memory_gb": peak,
            "generation_tokens": getattr(result, "generation_tokens", None),
            "prompt_tokens": getattr(result, "prompt_tokens", None)}


def _view(raw, width, height, parsed_points=None):
    points = raw["points"] if parsed_points is None else parsed_points
    kept, dropped = dedupe_points(points)
    return {"parsed": raw["ok"], "reason": raw["reason"], "points": kept,
            "n_invalid": raw["n_invalid"], "n_collapsed": dropped}


def run(keys, output_dir: Path, model_dir: Path | None = None) -> dict:
    _vlm.configure_offline()
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image

    model_dir = (model_dir or _vlm.DEFAULT_MODEL).expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError("本机模型目录不存在")
    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal 设备不可用")
    if output_dir.exists():
        raise FileExistsError("输出目录已存在，不覆盖")
    output_dir.mkdir()
    score_doc = json.loads(SCORE_PATH.read_text(encoding="utf-8"))
    rules = _rule_index(score_doc)
    truth = json.loads((ROOT / "data" / "_qc" / "manual_truth" / "markers.json").read_text(encoding="utf-8"))
    if truth.get("v") != 1 or not isinstance(truth.get("images"), dict):
        raise ValueError("人工标记文件结构非法")
    _save_json(output_dir / "prompt.json", {
        "body": PROMPT_BODY, "retry": PROMPT_RETRY,
        "full_prefix": "这是一张完整超声图。",
        "zoom_prefix": "这是超声图一块区域的 2 倍最近邻放大，不是原图。网格相对这张放大图，不要换算回原图。",
        "max_tokens": MAX_TOKENS, "temperature": 0.0, "zoom_scale": ZOOM_SCALE,
        "model_id": _vlm.MODEL_ID if model_dir == _vlm.DEFAULT_MODEL.resolve() else model_dir.name,
        "revision": _vlm.MODEL_REVISION if model_dir == _vlm.DEFAULT_MODEL.resolve() else None,
        "model_dir": str(model_dir),
        "prompt_id": PROMPT_ID,
        "coordinate_frame": "qwen3_vl_0_1000",
        "note": "提示要求 0–1000 网格，不写标记个数。像素换算是 x/1000*宽、y/1000*高。",
    })
    started = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        model, processor = load(str(model_dir), trust_remote_code=False)
    load_seconds = round(time.perf_counter() - started, 3)
    records = []
    for key in keys:
        if key not in ULTRASOUND:
            raise ValueError(f"不在这 10 张已标超声图里: {key}")
        mark = truth["images"][key]
        path = resolve_patient_image(ROOT / "data" / "patients", key)
        if digest(path) != mark["sha256"]:
            raise ValueError(f"{key} 的图像内容和人工标记时不一致")
        roi = rules[key]["roi"]
        with Image.open(path) as source:
            image = source.convert("RGB")
        zoom, zoom_meta = make_zoom(image, roi)
        views_out = {}
        parsed_views = {}
        for view, picture, size in (
                ("full", image, image.size), ("zoom", zoom, zoom.size)):
            first = _ask(generate, model, processor, apply_chat_template,
                         picture, prompt_for(view, size[0], size[1]), mx)
            parsed = parse_points(first["output_text"])
            second = None
            if not parsed["ok"]:
                second = _ask(generate, model, processor, apply_chat_template,
                              picture, PROMPT_RETRY, mx)
                parsed = parse_points(second["output_text"])
            grid_points, n_copied = drop_example(parsed["points"]) if parsed["ok"] else ([], 0)
            pixels = grid_to_pixels(grid_points, size[0], size[1]) if parsed["ok"] else {
                "points": [], "n_invalid": 0}
            final_points = pixels["points"]
            extra_invalid = 0
            if view == "zoom" and parsed["ok"]:
                mapped = map_zoom_points(pixels["points"], zoom_meta["origin"], ZOOM_SCALE,
                                        image.size[0], image.size[1])
                final_points = mapped["points"]
                extra_invalid = mapped["n_invalid"]
            kept = {**parsed, "points": final_points,
                    "n_invalid": parsed["n_invalid"] + pixels["n_invalid"] + extra_invalid}
            packed = _view(kept, image.size[0], image.size[1])
            packed["grid_points"] = grid_points
            packed["n_copied_example"] = n_copied
            packed.update({"retried": second is not None, "output_text": first["output_text"],
                           "retry_text": None if second is None else second["output_text"],
                           "generation_seconds": round(first["generation_seconds"] + (
                               0 if second is None else second["generation_seconds"]), 3),
                           "prompt_tokens": first["prompt_tokens"],
                           "peak_mlx_memory_gb": max(first["peak_mlx_memory_gb"],
                               0 if second is None else second["peak_mlx_memory_gb"]),
                           "n_unmapped": extra_invalid})
            views_out[view] = packed
            parsed_views[view] = packed
            print(f"{key} {view} parsed={packed['parsed']} n={len(packed['points'])}",
                  flush=True)
        record = {"key": key, "image_size": list(image.size), "roi": roi,
                  "zoom": zoom_meta, "human_points": mark["points"],
                  "views": parsed_views}
        records.append(record)
        _save_json(output_dir / (key.replace("/", "__") + ".json"), {
            "status": "unreviewed", "is_ground_truth": False, "key": key,
            "image_size": list(image.size), "roi": roi, "zoom": zoom_meta,
            "views": views_out,
            "note": "未经复核的模型文本。网格坐标已换成该视图像素；放大图再映回原图。",
        })
        comparison = summarize(records, rules)
        comparison["load_seconds"] = load_seconds
        comparison["model_dir"] = str(model_dir)
        comparison["partial"] = len(records) < len(keys)
        _save_json(output_dir / "comparison.json", comparison)
    return comparison


def _view_from_text(view_name: str, saved: dict, image_size, zoom_meta) -> dict:
    """按当时的重试规则重放已保存的模型文本。不加载模型。"""
    parsed = parse_points(saved.get("output_text") or "")
    if not parsed["ok"] and saved.get("retry_text"):
        parsed = parse_points(saved["retry_text"])
    size = image_size if view_name == "full" else zoom_meta["size"]
    grid_points, n_copied = drop_example(parsed["points"]) if parsed["ok"] else ([], 0)
    pixels = grid_to_pixels(grid_points, size[0], size[1]) if parsed["ok"] else {
        "points": [], "n_invalid": 0}
    final_points = pixels["points"]
    extra_invalid = 0
    if view_name == "zoom" and parsed["ok"]:
        mapped = map_zoom_points(pixels["points"], zoom_meta["origin"], ZOOM_SCALE,
                                image_size[0], image_size[1])
        final_points = mapped["points"]
        extra_invalid = mapped["n_invalid"]
    kept = {**parsed, "points": final_points,
            "n_invalid": parsed["n_invalid"] + pixels["n_invalid"] + extra_invalid}
    packed = _view(kept, image_size[0], image_size[1])
    packed["grid_points"] = grid_points
    packed["n_copied_example"] = n_copied
    return packed


def rescore(output_dir: Path) -> dict:
    """去掉被原样抄走的示范坐标后，用已保存文本重算。"""
    meta = json.loads((output_dir / "prompt.json").read_text(encoding="utf-8"))
    if meta.get("coordinate_frame") != "qwen3_vl_0_1000":
        raise ValueError("这个目录不是按 0–1000 网格保存的")
    rules = _rule_index(json.loads(SCORE_PATH.read_text(encoding="utf-8")))
    truth = json.loads((ROOT / "data" / "_qc" / "manual_truth" / "markers.json").read_text(encoding="utf-8"))
    records = []
    copied = 0
    for key in ULTRASOUND:
        path = output_dir / (key.replace("/", "__") + ".json")
        saved = json.loads(path.read_text(encoding="utf-8"))
        views = {}
        for name in ("full", "zoom"):
            views[name] = _view_from_text(name, saved["views"][name], saved["image_size"], saved["zoom"])
            copied += views[name]["n_copied_example"]
            for field in ("points", "grid_points", "n_copied_example", "n_collapsed", "n_invalid"):
                saved["views"][name][field] = views[name][field]
        if "示范坐标" not in saved.get("note", ""):
            saved["note"] = saved.get("note", "") + " 示范坐标 120,340 已从点里去掉。"
        _save_json(path, saved)
        records.append({"key": key, "human_points": truth["images"][key]["points"], "views": views})
    current = output_dir / "comparison.json"
    backup = output_dir / "comparison_with_copied_example.json"
    if not backup.exists():
        backup.write_text(current.read_text(encoding="utf-8"), encoding="utf-8")
    comparison = summarize(records, rules)
    comparison["copied_example_removed"] = list(EXAMPLE_GRID)
    comparison["n_copied_example"] = copied
    comparison["partial"] = False
    comparison["note"] += " 提示里的示范点 120,340 被原样抄出时已剔除。"
    _save_json(current, comparison)
    return comparison


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(_vlm.DEFAULT_MODEL), help="本机模型目录")
    parser.add_argument("--only", action="append", default=[], help="只跑指定的患者内相对路径，可重复")
    parser.add_argument("--output", help="新的结果目录；缺省写到 data/_qc/vlm_probe/run_*")
    parser.add_argument("--rescore", help="不加载模型，按当前规则重算已有结果目录")
    args = parser.parse_args(argv)
    if args.rescore:
        if args.only or args.output:
            parser.error("--rescore 不和 --only、--output 一起用")
        try:
            comparison = rescore(Path(args.rescore).expanduser().resolve())
        except (OSError, ValueError, KeyError) as exc:
            print(f"重算失败：{type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(f"已剔除示范点 {comparison['n_copied_example']} 个")
        for name in ("rule", "full", "zoom", "union"):
            item = comparison["totals"][name]
            print(f"{name} 对上{item['n_matched']} 漏{item['n_missed']} 多{item['n_extra']} "
                  f"未解析{item['n_unparsed']}")
        return 0
    keys = tuple(args.only) if args.only else ULTRASOUND
    if args.output:
        output = Path(args.output).expanduser().resolve()
    else:
        base = ROOT / "data" / "_qc" / "vlm_probe"
        if not base.exists():
            base.mkdir()
        output = base / time.strftime("run_%Y%m%d_%H%M%S")
    try:
        comparison = run(keys, output, Path(args.model))
    except (OSError, RuntimeError, ValueError, FileNotFoundError, KeyError) as exc:
        print(f"千问点位探针失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    totals = comparison["totals"]
    print(f"结果目录 {output}")
    for name in ("rule", "full", "zoom", "union"):
        item = totals[name]
        print(f"{name} 对上{item['n_matched']} 漏{item['n_missed']} 多{item['n_extra']} "
              f"未解析{item['n_unparsed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
