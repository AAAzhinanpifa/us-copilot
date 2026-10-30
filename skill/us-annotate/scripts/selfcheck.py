"""labelme JSON 存盘自检。用法：python selfcheck.py <json...>

输出 PASS/FAIL，FAIL 附具体原因。存盘前必须过。
规则与 us_copilot_core.labelme_io.validate_labelme 保持一致（本脚本随 Skill 独立安装，不依赖 core）。
"""
import json
import math
import sys
from pathlib import Path


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_doc(doc) -> list[str]:
    """坐标按像素下标严格判断：0 <= x < imageWidth、0 <= y < imageHeight。"""
    if not isinstance(doc, dict):
        return ["文档不是 JSON 对象"]
    errs: list[str] = []
    for k in ("version", "shapes", "imagePath", "imageHeight", "imageWidth"):
        if k not in doc:
            errs.append(f"缺字段 {k}")
    w, h = doc.get("imageWidth"), doc.get("imageHeight")
    size_ok = True
    for name, v in (("imageWidth", w), ("imageHeight", h)):
        if name in doc and not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            errs.append(f"{name} 必须是正整数: {v!r}")
            size_ok = False
    if "imageWidth" not in doc or "imageHeight" not in doc:
        size_ok = False
    shapes = doc.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        errs.append("shapes 为空")
        shapes = []
    for i, s in enumerate(shapes):
        if not isinstance(s, dict):
            errs.append(f"shape[{i}] 不是对象")
            continue
        label = s.get("label")
        if not isinstance(label, str) or not label.strip():
            errs.append(f"shape[{i}] label 为空")
        pts = s.get("points")
        if not isinstance(pts, list) or len(pts) < 3:
            errs.append(f"shape[{i}] 点数<3")
            pts = pts if isinstance(pts, list) else []
        for pt in pts:
            if not (isinstance(pt, (list, tuple)) and len(pt) == 2
                    and _is_num(pt[0]) and _is_num(pt[1])):
                errs.append(f"shape[{i}] 非法坐标点 {pt!r}")
                continue
            x, y = pt
            if size_ok and not (0 <= x < w and 0 <= y < h):
                errs.append(f"shape[{i}] 坐标越界 ({x},{y})，图像 {w}x{h}")
    ip = doc.get("imagePath", "")
    if not isinstance(ip, str) or not ip:
        errs.append(f"imagePath 非法: {ip!r}")
    elif "/" in ip or "\\" in ip:
        errs.append(f"imagePath 应为纯文件名: {ip}")
    return errs


def check(p: str) -> list[str]:
    try:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception as e:
        return [f"JSON 解析失败: {e}"]
    return check_doc(doc)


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
