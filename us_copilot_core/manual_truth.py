"""人工在原图上点出的测量标记。不是模型输出，不写入患者目录。"""
import hashlib
import json
import math
import time
from numbers import Integral, Real
from pathlib import Path

from .labelme_io import atomic_write_text

TRUTH_NAME = "markers.json"


def truth_path(qc_dir: str | Path) -> Path:
    return Path(qc_dir).resolve() / "manual_truth" / TRUTH_NAME


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_truth(path: Path) -> dict:
    if not path.exists():
        return {"v": 1, "is_ground_truth": True, "source": "human_click_original",
                "note": "标在无叠加原图上。未保存的图不是阴性。", "images": {}}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("v") != 1 or not isinstance(doc.get("images"), dict):
        raise ValueError("人工标记文件结构非法")
    return doc


def _point(value, width: int, height: int) -> list[int]:
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(not isinstance(v, Real) or isinstance(v, bool) or not math.isfinite(v) for v in value)):
        raise ValueError("标记点必须是 [x, y]")
    x, y = int(round(float(value[0]))), int(round(float(value[1])))
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"标记点 ({x},{y}) 超出图像 {width}x{height}")
    return [x, y]


def validate_mark(mark: dict, width: int, height: int) -> dict:
    """无标记必须显式 no_markers=true。有点时分组可选，每组恰好四点，不能重复占用。"""
    if not isinstance(mark, dict):
        raise ValueError("单张标记必须是对象")
    no_markers = mark.get("no_markers")
    if type(no_markers) is not bool:
        raise ValueError("no_markers 必须明确为 true 或 false")
    raw_points = mark.get("points") or []
    if not isinstance(raw_points, list):
        raise ValueError("points 必须是列表")
    points = [_point(p, width, height) for p in raw_points]
    if len({tuple(p) for p in points}) != len(points):
        raise ValueError("标记点不能重复")
    if no_markers and points:
        raise ValueError("标明无标记时不能再有点")
    if not no_markers and not points:
        raise ValueError("没有点时必须明确选择无标记，不能把没标当成阴性")
    groups = mark.get("groups") or []
    if not isinstance(groups, list) or any(not isinstance(g, list) for g in groups):
        raise ValueError("groups 必须是索引列表的列表")
    used = []
    clean_groups = []
    for group in groups:
        if len(group) != 4:
            raise ValueError("每个测量组必须恰好四个点；不确定的组先不要编")
        if any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(points) for i in group):
            raise ValueError("分组索引超出已标的点")
        if len(set(group)) != 4:
            raise ValueError("同一组里的点不能重复")
        used.extend(group)
        clean_groups.append([int(i) for i in group])
    if len(used) != len(set(used)):
        raise ValueError("同一个点不能分进两组")
    return {"no_markers": no_markers, "points": points, "groups": clean_groups,
            "ungrouped": [i for i in range(len(points)) if i not in set(used)]}


def match_points(human, detected, tolerance: float = 15) -> dict:
    """一个检测点只配一个人工点。距离不超过 tolerance 才算对上，按距离从近到远贪心。"""
    if tolerance < 0:
        raise ValueError("tolerance 不能为负")
    pairs = []
    for i, h in enumerate(human):
        for j, d in enumerate(detected):
            dist = math.hypot(float(h[0]) - float(d[0]), float(h[1]) - float(d[1]))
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


def save_mark(qc_dir: Path, key: str, image_path: Path, mark: dict, width: int, height: int) -> dict:
    if Path(key).is_absolute() or ".." in Path(key).parts:
        raise ValueError("标记键必须是患者内相对路径")
    checked = validate_mark(mark, width, height)
    path = truth_path(qc_dir)
    if not path.parent.exists():
        path.parent.mkdir()
    doc = load_truth(path)
    doc["images"][key] = {**checked, "sha256": _digest(image_path), "width": width, "height": height,
                          "marked_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    atomic_write_text(path, json.dumps(doc, ensure_ascii=False, indent=2))
    return {"path": str(path), "key": key, "n_points": len(checked["points"]),
            "no_markers": checked["no_markers"]}
