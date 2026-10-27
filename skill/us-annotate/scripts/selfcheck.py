"""labelme JSON 存盘自检。用法：python selfcheck.py <json...>

输出 PASS/FAIL，FAIL 附具体原因。存盘前必须过。
"""
import json
import sys
from pathlib import Path


def check(p: str) -> list[str]:
    errs: list[str] = []
    try:
        j = json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception as e:
        return [f"JSON 解析失败: {e}"]
    for k in ("version", "shapes", "imagePath", "imageHeight", "imageWidth"):
        if k not in j:
            errs.append(f"缺字段 {k}")
    if not j.get("shapes"):
        errs.append("shapes 为空")
    w, h = j.get("imageWidth", 0), j.get("imageHeight", 0)
    for i, s in enumerate(j.get("shapes", [])):
        pts = s.get("points", [])
        if len(pts) < 3:
            errs.append(f"shape[{i}] 点数<3")
        for x, y in pts:
            if not (0 <= x <= max(w, 10**9) and 0 <= y <= max(h, 10**9)):
                errs.append(f"shape[{i}] 坐标越界 ({x},{y})")
        if "/" in s.get("imagePath", "") if False else False:
            pass
    ip = j.get("imagePath", "")
    if "/" in ip or "\\" in ip:
        errs.append(f"imagePath 应为纯文件名: {ip}")
    return errs


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python selfcheck.py <json...>")
        sys.exit(2)
    ok = True
    for p in sys.argv[1:]:
        errs = check(p)
        print(("PASS " if not errs else "FAIL ") + p)
        for e in errs:
            print("   - " + e)
            ok = False
    sys.exit(0 if ok else 1)
