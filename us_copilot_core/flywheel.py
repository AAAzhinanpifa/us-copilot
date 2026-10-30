"""飞轮统计：患者内修正衰减 + 跨患者冷启动 + 边界偏差。"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

# 每个 label 至少攒够这么多个"可比病灶"，才认为偏差统计能用来做校准（经验值，非统计检验）。
MIN_LESIONS_FOR_BIAS = 10


def boundary_bias(records: list[dict]) -> dict:
    """按 label 汇总人对 AI 轮廓的带符号位移（正=向外扩）。

    只统计 v>=2 记录里 status=matched 且位移可算的病灶；label 取人改后的 label。
    用来回答"MedSAM2 是否系统性偏小、各类病灶是否一致"：
    frac_expanded 接近 1 或 0 说明方向一致，约 0.5 说明没有系统性方向，不该做校准。
    enough=False 时样本不足，只能当线索。
    """
    vals: dict[str, list[tuple[float, float | None]]] = defaultdict(list)
    n_with = n_without = 0
    for r in records:
        if r.get("v", 1) < 2:
            n_without += 1
            continue
        n_with += 1
        for les in r.get("lesions", []):
            if les.get("status") == "matched" and les.get("displacement_px") is not None:
                vals[les.get("label_after") or "?"].append(
                    (les["displacement_px"], les.get("displacement_rel")))
    by_label = {}
    for label, items in sorted(vals.items()):
        px = [p for p, _ in items]
        rel = [r for _, r in items if r is not None]
        by_label[label] = {
            "n": len(px),
            "mean_px": round(statistics.fmean(px), 3),
            "median_px": round(statistics.median(px), 3),
            "std_px": round(statistics.pstdev(px), 3) if len(px) > 1 else None,
            "mean_rel": round(statistics.fmean(rel), 4) if rel else None,
            "frac_expanded": round(sum(p > 0 for p in px) / len(px), 3),
            "enough": len(px) >= MIN_LESIONS_FOR_BIAS,
        }
    return {"by_label": by_label, "n_records_with_displacement": n_with,
            "n_records_without_displacement": n_without,
            "min_lesions_for_bias": MIN_LESIONS_FOR_BIAS}


def build_curves(root: str | Path) -> dict:
    """汇总所有患者的 _corrections.jsonl。

    - within_patient：每患者按时间排序的 px_changed 序列（L1 证据）
    - cold_start：每患者第一条修正的 px_changed（L2 证据：只看第一笔，
      此时尚无患者内适应，测到的差异只能来自跨患者累积）
    - boundary_bias：按 label 的带符号边界位移统计（见 boundary_bias）
    """
    per_patient: dict[str, list] = defaultdict(list)
    for jl in sorted(Path(root).rglob("_corrections.jsonl")):
        pid = jl.parent.name
        for line in jl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            per_patient[pid].append(json.loads(line))
    ordered = {pid: sorted(rs, key=lambda r: r.get("ts", ""))
               for pid, rs in sorted(per_patient.items())}
    within = {pid: [r["px_changed"] for r in rs] for pid, rs in ordered.items()}
    cold = {pid: (rs[0]["px_changed"] if rs else None) for pid, rs in ordered.items()}
    return {"within_patient": within, "cold_start": cold,
            "boundary_bias": boundary_bias([r for rs in ordered.values() for r in rs]),
            "n_patients": len(per_patient)}
