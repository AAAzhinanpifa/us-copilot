"""修正回收：单图记账 + 患者级批量 diff。

幂等靠内容游标：_recycled.json 记录每个 JSON 上次入账时 (AI 基线, 当前) shapes 的哈希。
内容没变就不重复记账；人再次修改后哈希变化，才算一笔新修正。
"""
import hashlib
import json
import time
from pathlib import Path

from . import boundary
from .labelme_io import AI_BASELINE_DIR, atomic_write_text, poly_mask

_CURSOR = "_recycled.json"


def _iou(a, b) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum()) or 1
    return round(inter / union, 4)


def _shapes(p: str | Path):
    return json.loads(Path(p).read_text(encoding="utf-8")).get("shapes")


def _digest(before_shapes, after_shapes) -> str:
    s = json.dumps([before_shapes, after_shapes], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _load_cursor(d: Path) -> dict:
    p = d / _CURSOR
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_cursor(d: Path, cur: dict) -> None:
    atomic_write_text(d / _CURSOR, json.dumps(cur, ensure_ascii=False, indent=2, sort_keys=True))


def _cursor_key(d: Path, json_path: str | Path) -> str | None:
    p = Path(json_path).resolve()
    return p.relative_to(d).as_posix() if p.is_relative_to(d) else None


def log_correction(patient_dir: str | Path, image_path: str,
                   before_json: str, after_json: str,
                   seconds: float | None = None) -> dict:
    """记录一次人工修正：before/after 为两个 labelme JSON 路径。

    写入患者目录下 _corrections.jsonl —— 飞轮曲线的唯一数据来源。
    after 位于患者目录内时同步推进回收游标，之后 recycle 不会把同一笔修正再记一次。
    """
    d = Path(patient_dir).resolve()
    a, b = poly_mask(before_json), poly_mask(after_json)
    rec = {
        "v": 2,
        "image": Path(image_path).name,
        "iou": _iou(a, b),
        "px_changed": int((a != b).sum()),
        "area_ratio": round(float(b.sum()) / (float(a.sum()) or 1.0), 4),
        "seconds": seconds,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    # v2：逐病灶的带符号边界位移（正=向外扩，负=向内缩），见 boundary.py
    rec.update(boundary.compare_docs(json.loads(Path(before_json).read_text(encoding="utf-8")),
                                     json.loads(Path(after_json).read_text(encoding="utf-8"))))
    with (d / "_corrections.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    key = _cursor_key(d, after_json)
    if key is not None:
        cur = _load_cursor(d)
        cur[key] = _digest(_shapes(before_json), _shapes(after_json))
        _save_cursor(d, cur)
    return rec


def recycle(patient_dir: str | Path) -> dict:
    """批量回收：diff 该患者所有 _ai_original/（含 ref/ 下的）与当前 JSON。

    只把"人改过"（shapes 有差异）且自上次回收后内容有变化的记入回流库；
    AI 写入本身不算修正，重复调用不会重复记账。
    """
    d = Path(patient_dir).resolve()
    bak_dirs = sorted(p for p in d.rglob(AI_BASELINE_DIR) if p.is_dir())
    if not bak_dirs:
        return {"n": 0, "records": [], "note": "无 _ai_original/，无可回收修正"}
    recs, n_skipped = [], 0
    for bak_dir in bak_dirs:
        for bjson in sorted(bak_dir.glob("*.json")):
            cur_json = bak_dir.parent / bjson.name
            if not cur_json.exists():
                continue
            before, after = _shapes(bjson), _shapes(cur_json)
            if before == after:
                continue
            if _load_cursor(d).get(_cursor_key(d, cur_json)) == _digest(before, after):
                n_skipped += 1
                continue
            recs.append(log_correction(d, cur_json, str(bjson), str(cur_json)))
    return {"n": len(recs), "records": recs, "n_already_recycled": n_skipped}
