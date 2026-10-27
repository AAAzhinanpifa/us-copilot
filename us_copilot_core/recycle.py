"""修正回收：单图记账 + 患者级批量 diff。"""
import json
import time
from pathlib import Path

from .labelme_io import poly_mask


def _iou(a, b) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum()) or 1
    return round(inter / union, 4)


def log_correction(patient_dir: str | Path, image_path: str,
                   before_json: str, after_json: str,
                   seconds: float | None = None) -> dict:
    """记录一次人工修正：before/after 为两个 labelme JSON 路径。

    写入患者目录下 _corrections.jsonl —— 飞轮曲线的唯一数据来源。
    """
    a, b = poly_mask(before_json), poly_mask(after_json)
    rec = {
        "image": Path(image_path).name,
        "iou": _iou(a, b),
        "px_changed": int((a != b).sum()),
        "area_ratio": round(float(b.sum()) / (float(a.sum()) or 1.0), 4),
        "seconds": seconds,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    log = Path(patient_dir) / "_corrections.jsonl"
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def _same_shapes(p1: Path, p2: Path) -> bool:
    j1 = json.loads(p1.read_text(encoding="utf-8"))
    j2 = json.loads(p2.read_text(encoding="utf-8"))
    return j1.get("shapes") == j2.get("shapes")


def recycle(patient_dir: str | Path) -> dict:
    """批量回收：diff 该患者全部 _ai_original/ 与当前 JSON。

    只把"人改过"（shapes 有差异）的记入回流库；AI 写入本身不算修正。
    """
    d = Path(patient_dir)
    bak = d / "_ai_original"
    if not bak.exists():
        return {"n": 0, "records": [], "note": "无 _ai_original/，无可回收修正"}
    recs = []
    for bjson in sorted(bak.glob("*.json")):
        cur = d / bjson.name
        if not cur.exists() or _same_shapes(bjson, cur):
            continue
        recs.append(log_correction(d, cur, str(bjson), str(cur)))
    return {"n": len(recs), "records": recs}
