"""真实患者数据 → 脱敏研究副本。

用法：python deidentify.py <源患者目录> <目标目录，如 .../data/patients/P001>
- jpg/png：文件名去掉"(姓名)"后复制；
- PDF：复制为 report.pdf（注意：PDF 内部仍含患者信息，副本仅限本机使用）。
"""
import re
import shutil
import sys
from pathlib import Path


def main(src: str, dst: str) -> None:
    src, dst = Path(src).expanduser(), Path(dst).expanduser()
    if not src.is_dir():
        sys.exit(f"源目录不存在: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    n_img = 0
    for f in sorted(src.iterdir()):
        if f.suffix.lower() == ".pdf":
            shutil.copy2(f, dst / "report.pdf")
            print(f"报告: {f.name} -> report.pdf")
        elif f.suffix.lower() in (".jpg", ".jpeg", ".png"):
            name = re.sub(r"\(.*?\)", "", f.stem).strip()
            shutil.copy2(f, dst / (name + f.suffix.lower()))
            n_img += 1
    print(f"完成：{n_img} 张图 + 报告 -> {dst}")
    print("提醒：副本仅限本机使用，不进 git、不上传、不进作业截图。")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
