"""飞轮统计：患者内修正衰减 + 跨患者冷启动。"""
import json
from collections import defaultdict
from pathlib import Path


def build_curves(root: str | Path) -> dict:
    """汇总所有患者的 _corrections.jsonl。

    - within_patient：每患者按时间排序的 px_changed 序列（L1 证据）
    - cold_start：每患者第一条修正的 px_changed（L2 证据：只看第一笔，
      此时尚无患者内适应，测到的差异只能来自跨患者累积）
    """
    per_patient: dict[str, list] = defaultdict(list)
    for jl in sorted(Path(root).rglob("_corrections.jsonl")):
        pid = jl.parent.name
        for line in jl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            per_patient[pid].append(json.loads(line))
    within = {pid: [r["px_changed"] for r in sorted(rs, key=lambda r: r.get("ts", ""))]
              for pid, rs in per_patient.items()}
    cold = {pid: (rs[0]["px_changed"] if rs else None)
            for pid, rs in sorted(per_patient.items())}
    return {"within_patient": within, "cold_start": cold,
            "n_patients": len(per_patient)}
