"""US-Copilot Windows 预标注包：审查版 + ResUNet 定位器 + MedSAM2。

在 Windows x64 上运行；权重来自用户已授权的本机目录，通过参数显式给出。
不包含任何患者影像、报告、判定库、训练记录或 CUDA 运行时。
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
# PyPI 只提供 antlr4 4.9.3 的源码包，hydra 1.3.7 却要求 4.9.*。
# 先在构建机把它做成纯 Python wheel，pip 才能按 --only-binary 规则解析。
ANTLR_SDIST_URL = (
    "https://files.pythonhosted.org/packages/3e/38/"
    "7859ff46355f76f8d19459005ca000b6e7012f2f1ca597746cbcd1fbfe5e/"
    "antlr4-python3-runtime-4.9.3.tar.gz"
)
DEPENDENCIES = [
    "numpy", "opencv-python-headless", "pillow", "PyMuPDF", "tqdm",
    "hydra-core==1.3.7", "omegaconf==2.3.1", "antlr4-python3-runtime==4.9.3",
    "iopath==0.1.9", "portalocker",
    "torch", "torchvision", "segmentation-models-pytorch",
]
CORE_FILES = [
    "__init__.py", "labelme_io.py", "review_shapes.py", "review_app.py", "review_image_io.py",
    "auto_annotate.py", "annotate.py", "infer.py", "medsam2_backend.py", "localizer.py",
    "localizer_model.py", "report.py", "reference.py", "caliper.py", "folder_pipeline.py",
    "twin_matching.py", "qc.py", "pipeline_review.py", "retrieval.py", "patients.py",
]


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        print("Downloading", url, flush=True)
        with urllib.request.urlopen(url, timeout=180) as response:
            destination.write_bytes(response.read())
    return destination


def ensure_antlr_wheel(cache):
    """把 hydra 依赖的 antlr4 4.9.3 源码包转成可跨平台安装的 wheel。"""
    wheel = cache / "wheels"
    wheel.mkdir(parents=True, exist_ok=True)
    pattern = "antlr4_python3_runtime-4.9.3-*.whl"
    if any(wheel.glob(pattern)):
        return
    sdist = download(
        ANTLR_SDIST_URL,
        cache / "antlr-src" / "antlr4-python3-runtime-4.9.3.tar.gz",
    )
    subprocess.check_call([
        sys.executable, "-m", "pip", "wheel", "--no-deps",
        "--wheel-dir", str(wheel), str(sdist),
    ])
    if not any(wheel.glob(pattern)):
        raise RuntimeError("antlr4-python3-runtime 4.9.3 wheel 构建失败")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--localizer", type=Path, required=True, help="已授权的 ResUNet best.pth")
    ap.add_argument("--output", type=Path, default=ROOT / "dist" / "US-Copilot-Windows-Auto")
    ap.add_argument("--cache", type=Path, default=ROOT / "dist" / "windows-auto-cache")
    ap.add_argument("--zip", action="store_true")
    args = ap.parse_args()
    # 允许在 macOS 上构建 Windows 包：wheel 强制指定 win_amd64/cp312，
    # 不在本机执行 Windows 的 python.exe；运行时自检交给 Windows 云端/目标机。
    if not args.localizer.is_file():
        raise SystemExit("定位器权重不存在")
    medsam2 = ROOT / "models" / "MedSAM2"
    checkpoint = medsam2 / "checkpoints" / "MedSAM2_2411.pt"
    if not checkpoint.is_file():
        raise SystemExit("缺少 models/MedSAM2/checkpoints/MedSAM2_2411.pt")
    output = args.output.resolve()
    allowed = (ROOT / "dist").resolve()
    if allowed not in output.parents or output.name != "US-Copilot-Windows-Auto":
        raise SystemExit("--output 必须是项目 dist/US-Copilot-Windows-Auto")
    # dist 下的构建产物原地覆盖刷新；不做批量删除，避免误伤工作区。
    runtime, app = output / "runtime", output / "app"
    runtime.mkdir(parents=True, exist_ok=True)
    app.mkdir(parents=True, exist_ok=True)
    archive = download(PYTHON_URL, args.cache / "python-embed.zip")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(runtime)
    for pth in runtime.glob("python*._pth"):
        lines = [line for line in pth.read_text(encoding="utf-8").splitlines()
                 if not line.strip().startswith("#")]
        for line in ("import site", "../app"):
            if line not in lines:
                lines.append(line)
        pth.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if sys.platform == "win32":
        pip = download(GET_PIP_URL, args.cache / "get-pip.py")
        subprocess.check_call([str(runtime / "python.exe"), str(pip), "--no-warn-script-location"])
    wheel = args.cache / "wheels"
    wheel.mkdir(parents=True, exist_ok=True)
    ensure_antlr_wheel(args.cache)
    # 使用 PyPI 的 CPU 轮子：目标电脑不必配置 CUDA，后续可单独升级 CUDA 版。
    subprocess.check_call([sys.executable, "-m", "pip", "download", "--only-binary=:all:",
                           "--platform", "win_amd64", "--python-version", "3.12",
                           "--implementation", "cp", "--abi", "cp312", "--abi", "abi3", "--abi", "none",
                           "--find-links", str(wheel),
                           "--index-url", "https://pypi.org/simple",
                           "--dest", str(wheel), *DEPENDENCIES])
    if sys.platform == "win32":
        subprocess.check_call([str(runtime / "python.exe"), "-m", "pip", "install", "--no-index",
                               "--find-links", str(wheel), "--no-compile", *DEPENDENCIES])
    else:
        # wheel 本质是 zip；Mac 上直接展开到内嵌 site-packages，不运行 Windows python.exe。
        site = runtime / "Lib" / "site-packages"
        site.mkdir(parents=True, exist_ok=True)
        for whl in sorted(wheel.glob("*.whl")):
            with zipfile.ZipFile(whl) as zf:
                zf.extractall(site)
    (app / "us_copilot_core").mkdir(parents=True, exist_ok=True)
    (app / "scripts").mkdir(parents=True, exist_ok=True)
    for name in sorted(set(CORE_FILES)):
        shutil.copy2(ROOT / "us_copilot_core" / name, app / "us_copilot_core" / name)
    for name in ("review_app.py", "review_gallery.py"):
        shutil.copy2(ROOT / "scripts" / name, app / "scripts" / name)
    # 仅复制推理所需源码、配置和权重。
    model_out = app / "models" / "MedSAM2"
    model_out.mkdir(parents=True, exist_ok=True)
    for package in ("sam2", "efficient_track_anything"):
        shutil.copytree(medsam2 / package, model_out / package,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
                        dirs_exist_ok=True)
    required = Path("efficient_track_anything/modeling/efficienttam_utils.py")
    if not (model_out / required).is_file():
        raise RuntimeError(f"预标注包缺少 {required.as_posix()}")
    (model_out / "checkpoints").mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, model_out / "checkpoints" / checkpoint.name)
    for name in ("LICENSE", "README.md"):
        shutil.copy2(medsam2 / name, model_out / name)
    (app / "models" / "localizer").mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.localizer, app / "models" / "localizer" / "best.pth")
    shutil.copy2(ROOT / "packaging" / "windows" / "Start-US-Copilot.bat", output / "Start-US-Copilot.bat")
    (output / "使用说明.txt").write_text(
        "US-Copilot Windows 预标注版\n\n"
        "1. 完整解压后双击 Start-US-Copilot.bat，不要直接在 zip 内运行。\n"
        "2. 首次先点“模型自检”，确认两个模型能加载；本版默认 CPU，无需配置 CUDA。\n"
        "3. 点“自动出草稿”，选择患者文件夹（图片，可含 PDF）。\n"
        "4. 等待定位与分割完成，然后点“开始 / 继续审查”。\n"
        "5. 机器输出只是草稿，必须人工终审；原图只读，输出写 workspace。\n"
        "6. 导出时请选择空文件夹。关闭命令行窗口即退出。\n\n"
        "本包已包含获授权的定位器与 MedSAM2 权重；不得二次分发到公共仓库。\n"
        "不含患者影像、报告或训练记录。MedSAM2 采用 Apache 2.0，许可证随包。\n"
        "如后续自行升级 CUDA 版 PyTorch，本机后端会自动使用 NVIDIA GPU。\n",
        encoding="utf-8-sig")
    workspace = output / "workspace"
    if workspace.exists() and any(workspace.iterdir()):
        raise RuntimeError("构建目录 workspace 非空，请先人工核对旧判定数据后再构建。")
    workspace.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        subprocess.check_call([str(runtime / "python.exe"), "-c",
                               "import sys; sys.path.insert(0,'../app'); import torch, cv2, numpy; "
                               "from us_copilot_core import auto_annotate; print('imports OK', torch.__version__)"], cwd=output)
        subprocess.check_call([str(runtime / "python.exe"), "-c",
                               "import sys; sys.path.insert(0,'../app'); "
                               "from us_copilot_core.auto_annotate import self_test; print(self_test())"], cwd=output)
    manifest = {"edition": "portable-auto-annotate", "platform": "windows-amd64",
                "python": PYTHON_VERSION, "includes_model": True, "includes_patient_data": False,
                "device_default": "cpu", "medsam2_license": "Apache-2.0"}
    (output / "build-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sensitive = {".jpg", ".jpeg", ".png", ".pdf", ".dcm"}
    forbidden = [
        p for p in output.rglob("*")
        if p.is_file() and p.suffix.lower() in sensitive
        and p.relative_to(output).parts[0] != "runtime"
    ]
    if forbidden:
        raise RuntimeError("产物含不应分发的影像/报告：" + str(forbidden[:3]))
    print("Built", output)
    if args.zip:
        print("Built", shutil.make_archive(str(output), "zip", output.parent, output.name))


if __name__ == "__main__":
    main()
