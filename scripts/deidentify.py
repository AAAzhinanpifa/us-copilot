"""真实患者数据 → 脱敏研究副本。

用法：python deidentify.py <源患者目录> <目标目录，如 .../data/patients/P001>
- jpg/png：文件名去掉"(姓名)"后复制；
- PDF：复制为 report.pdf（注意：PDF 内部仍含患者信息，副本仅限本机使用）。
"""
import filecmp
import re
import shutil
import sys
from pathlib import Path


def main(src: str, dst: str) -> None:
    src, dst = Path(src).expanduser(), Path(dst).expanduser()
    if not src.is_dir():
        sys.exit(f"源目录不存在: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    n_img = n_dup = 0
    seen: dict[str, Path] = {}
    # 递归：真实数据里有的患者把部分图放在 data/ 子目录（顶层扫描会静默漏图）
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        if f.suffix.lower() == ".pdf":
            shutil.copy2(f, dst / "report.pdf")
            print("报告 -> report.pdf")
        elif f.suffix.lower() in (".jpg", ".jpeg", ".png"):
            name = re.sub(r"\(.*?\)", "", f.stem).strip() + f.suffix.lower()
            if name in seen:
                # 同名且内容一致（真实数据里 data/ 子目录常是顶层图的副本）→ 去重跳过；
                # 同名但内容不同 → 会互相覆盖，宁可报错也不丢图。
                # 报错不带源目录名（目录名含姓名）。
                if filecmp.cmp(seen[name], f, shallow=False):
                    n_dup += 1
                    continue
                sys.exit(f"脱敏后重名且内容不同，拒绝覆盖: {name}")
            seen[name] = f
            shutil.copy2(f, dst / name)
            n_img += 1
    print(f"完成：{n_img} 张图 + 报告 -> {dst}" + (f"（跳过 {n_dup} 张内容相同的重复图）" if n_dup else ""))
    print("提醒：副本仅限本机使用，不进 git、不上传、不进作业截图。")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
