"""冒烟测试：模拟人工修正 → 回收 → 飞轮统计。

用法：python scripts/smoke_flywheel.py
它会：①补齐缺失的 _ai_original 备份 ②把 P001 一张图的多边形改小
（模拟人在 labelme 里的修正）③recycle 记账 ④打印飞轮统计。
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import flywheel, recycle  # noqa: E402

P1 = ROOT / "data" / "patients" / "P001"


def main() -> None:
    # ① 补齐缺失备份
    n_backfill = 0
    for j in P1.glob("*.json"):
        bak = P1 / "_ai_original" / j.name
        if not bak.exists():
            shutil.copy2(j, bak)
            n_backfill += 1
    print(f"补齐备份：{n_backfill} 个")

    # ② 模拟人工修正：取第一张图，把多边形整体向内收 25%
    target = sorted(P1.glob("*.json"))[0]
    doc = json.loads(target.read_text(encoding="utf-8"))
    w, h = doc["imageWidth"], doc["imageHeight"]
    cx, cy = w / 2, h * 0.55
    for s in doc["shapes"]:
        s["points"] = [[round(cx + (x - cx) * 0.75, 1), round(cy + (y - cy) * 0.75, 1)]
                       for x, y in s["points"]]
    target.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"模拟修正：{target.name}（多边形收窄 25%）")

    # ③ 回收
    r = recycle.recycle(P1)
    print(f"回收：{r['n']} 条")
    for rec in r["records"]:
        print("  ", json.dumps(rec, ensure_ascii=False))

    # ④ 飞轮
    print("飞轮统计：")
    print(json.dumps(flywheel.build_curves(ROOT / "data" / "patients"),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
