"""US-Copilot Windows 绿色审查版：离线打包（需 Windows x64）。

在 Windows 上执行：
    py -3.12 packaging/windows/build_portable.py --output dist/US-Copilot-Windows --zip

生成的目录可整体压缩为 zip；用户解压后双击 Start-US-Copilot.bat。
首次打包需联网下载官方 Python 运行时、pip 和 wheel，之后可用 --cache 复用。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_VERSION = "3.12.10"
PYTHON_URL = f"https://www.python.org/ftp/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-embed-amd64.zip"
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        print("Downloading", url, flush=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            destination.write_bytes(response.read())
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "US-Copilot-Windows")
    parser.add_argument("--cache", type=Path, default=ROOT / "dist" / "windows-build-cache")
    parser.add_argument("--zip", action="store_true", help="同时生成 zip 分发包")
    args = parser.parse_args()
    if sys.platform != "win32":
        raise SystemExit("请在 Windows x64 上构建；本脚本生成 Windows 运行环境，不能在 macOS 上直接打包。")
    output = args.output.resolve()
    # 仅允许重建本脚本自己的默认产物；禁止 --output 指向源码、home 或盘符根目录。
    allowed = (ROOT / "dist").resolve()
    if output == allowed or allowed not in output.parents or output.name != "US-Copilot-Windows":
        raise SystemExit("--output 必须是项目 dist/US-Copilot-Windows，避免误删其他目录。")
    if output.exists():
        shutil.rmtree(output)
    runtime = output / "runtime"
    app = output / "app"
    runtime.mkdir(parents=True)
    app.mkdir()
    archive = download(f"https://www.python.org/ftp/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-amd64.exe",
                       args.cache / "python-installer.exe")
    # 官方 /layout 只产生 MSI 载荷，不是 Python 安装目录。展开 release MSI，
    # 按标准 CPython 布局组装；不要在机器上安装 Python 或修改注册表。
    layout = args.cache / "python-layout"
    payload = args.cache / "python-payload"
    if not (layout / "python.exe").is_file():
        subprocess.check_call([str(archive), "/quiet", "/layout", str(payload)], timeout=300)
        for package in ("core", "exe", "lib", "tcltk"):
            msi = payload / f"{package}.msi"
            if not msi.is_file():
                raise RuntimeError("Missing official Python MSI: " + str(msi))
            destination = args.cache / "msi" / package
            subprocess.check_call(["msiexec", "/a", str(msi), "/qn",
                                   "TARGETDIR=" + str(destination)], timeout=300)
            candidates = [p for p in destination.rglob("python.exe")]
            if package == "exe":
                if len(candidates) != 1:
                    raise RuntimeError("Cannot locate python.exe in exe.msi")
                python_root = candidates[0].parent
                shutil.copytree(python_root, layout, dirs_exist_ok=True)
            else:
                matches = [p for p in destination.rglob("python.exe")]
                if len(matches) != 1:
                    raise RuntimeError("Cannot locate CPython root in " + package + ".msi")
                shutil.copytree(matches[0].parent, layout, dirs_exist_ok=True)
    shutil.copytree(layout, runtime, dirs_exist_ok=True)
    for pth in runtime.glob("python*._pth"):
        lines = [line for line in pth.read_text(encoding="utf-8").splitlines()
                 if not line.strip().startswith("#")]
        if "import site" not in lines:
            lines.append("import site")
        if "../app" not in lines:
            lines.append("../app")
        pth.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pip = download(GET_PIP_URL, args.cache / "get-pip.py")
    subprocess.check_call([str(runtime / "python.exe"), str(pip), "--no-warn-script-location"])
    wheel = args.cache / "wheels"
    wheel.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([sys.executable, "-m", "pip", "download", "--only-binary=:all:",
                           "--dest", str(wheel), "numpy", "opencv-python-headless"])
    subprocess.check_call([str(runtime / "python.exe"), "-m", "pip", "install", "--no-index",
                           "--find-links", str(wheel), "--no-compile",
                           "numpy", "opencv-python-headless"])
    if not (runtime / "DLLs" / "_tkinter.pyd").is_file() or not (runtime / "Lib" / "tkinter").is_dir():
        raise RuntimeError("Portable Python is missing tkinter; folder picker cannot work.")
    # 白名单：审查版只携带必要模块，不复制整个脚本目录或任何数据/模型目录。
    (app / "scripts").mkdir()
    (app / "us_copilot_core").mkdir()
    for name in ("__init__.py", "labelme_io.py", "review_shapes.py", "review_app.py", "review_image_io.py"):
        shutil.copy2(ROOT / "us_copilot_core" / name, app / "us_copilot_core" / name)
    for name in ("review_app.py", "review_gallery.py"):
        shutil.copy2(ROOT / "scripts" / name, app / "scripts" / name)
    (app / "README-PORTABLE.txt").write_text(
        "US-Copilot portable review edition. See the root 使用说明.txt.\n", encoding="utf-8")
    shutil.copy2(ROOT / "packaging" / "windows" / "Start-US-Copilot.bat", output / "Start-US-Copilot.bat")
    (output / "使用说明.txt").write_text(
        "US-Copilot Windows 绿色审查版\n\n"
        "1. 完整解压本压缩包，不要在 zip 内直接运行。\n"
        "2. 双击 Start-US-Copilot.bat，浏览器会打开工作台。\n"
        "3. 点“导入图片与标注”，选择图片与同名 Labelme JSON 所在文件夹。\n"
        "4. 点“开始 / 继续审查”；人工修改保存在 workspace，不改原图。\n"
        "5. 导出时请选择一个新的空文件夹。\n"
        "6. 关闭黑色命令行窗口即退出本机服务。\n\n"
        "本版不含机器预标注模型，不需要 NVIDIA 驱动或 CUDA。\n"
        "请仅在本机使用；不要把本机服务开放到局域网或公网。\n", encoding="utf-8")
    (output / "workspace").mkdir()
    subprocess.check_call([str(runtime / "python.exe"), "-c",
                           "import sys,json,cv2,numpy,tkinter; sys.path.insert(0,'../app'); "
                           "import us_copilot_core.review_app; print('self-check OK')"],
                          cwd=output)
    forbidden = [p for p in output.rglob("*") if p.suffix.lower() in
                 {".jpg", ".jpeg", ".png", ".pdf", ".pth", ".pt", ".onnx", ".dcm"}]
    if forbidden:
        raise RuntimeError("产物含不应分发的数据/权重：" + str(forbidden[:3]))
    (output / "build-manifest.json").write_text(json.dumps({
        "edition": "portable-review", "platform": "windows-amd64",
        "python": PYTHON_VERSION, "includes_model": False,
        "includes_patient_data": False}, indent=2), encoding="utf-8")
    print("Built", output)
    if args.zip:
        archive_path = shutil.make_archive(str(output), "zip", output.parent, output.name)
        print("Built", archive_path)


if __name__ == "__main__":
    main()
