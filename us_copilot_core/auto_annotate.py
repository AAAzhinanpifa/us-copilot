"""可选的自动预标注：定位器 → MedSAM2 → 统一终审草稿。

调用现有流水线，不改模型算法。源患者目录只读；中间掩膜与机器 JSON 只写
独立工作区。默认 CPU，避免不同电脑 CUDA 版本造成整个应用不可用。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from .labelme_io import atomic_write_text


def app_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_localizer_checkpoint() -> Path:
    return app_root() / "models" / "localizer" / "best.pth"


def medsam2_root() -> Path:
    return app_root() / "models" / "MedSAM2"


def model_status() -> dict:
    """不加载 torch 的快速状态；机器自检另做，避免打开工作台卡住。"""
    localizer = Path(os.environ.get("US_LOCALIZER_CHECKPOINT") or default_localizer_checkpoint())
    medsam2 = Path(os.environ.get("US_MEDSAM2_ROOT") or medsam2_root())
    return {
        "available": localizer.is_file() and (medsam2 / "checkpoints" / "MedSAM2_2411.pt").is_file(),
        "localizer_present": localizer.is_file(),
        "medsam2_present": (medsam2 / "checkpoints" / "MedSAM2_2411.pt").is_file(),
        "localizer_name": localizer.name if localizer.is_file() else "",
        "medsam2_name": "MedSAM2_2411.pt" if (medsam2 / "checkpoints" / "MedSAM2_2411.pt").is_file() else "",
        "mode": "CPU portable (no CUDA required)",
    }


def self_test() -> dict:
    """只在用户主动点击时执行：实际加载两模型，报告 CUDA 可用性与设备。"""
    status = model_status()
    if not status["available"]:
        raise FileNotFoundError("缺少预标注模型文件；请使用带 models 的完整预标注包。")
    import torch
    from .localizer_model import Localizer
    checkpoint = Path(os.environ.get("US_LOCALIZER_CHECKPOINT") or default_localizer_checkpoint())
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("args", {}).get("model") == "resunet":
        import segmentation_models_pytorch as smp
        args = payload["args"]
        model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
        model.load_state_dict(payload["state"], strict=True)
    else:
        model = Localizer()
        model.load_state_dict(payload["model"])
    model.eval()
    from . import medsam2_backend
    medsam2_backend._ensure()
    return {**status, "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": medsam2_backend._device,
            "message": "模型加载成功；有 CUDA 时自动使用，否则使用 CPU。"}


def generate_drafts(source: Path, workspace: Path, job: dict, checkpoint=None) -> dict:
    """从原始患者文件夹生成机器草稿；源目录全程只读。

    在 job 内建一个 work/ 软链接指向源目录，沿用现有流水线 source_dir 规则，
    但使所有 JSON/_predictions 写入 job 工作区而不是患者原件。
    """
    from . import folder_pipeline, localizer, pipeline_review, review_app
    source = Path(source).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError("请选择包含超声图片的患者文件夹。")
    checkpoint = Path(checkpoint or os.environ.get("US_LOCALIZER_CHECKPOINT") or default_localizer_checkpoint())
    if not model_status()["available"]:
        raise FileNotFoundError("缺少预标注模型；请使用完整预标注包。")
    if not checkpoint.is_file():
        raise FileNotFoundError("缺少定位器权重。")
    root = review_app.job_dir(workspace, job["id"])
    work = root / "work"
    work.mkdir(exist_ok=True)
    alias = work / "input"
    if alias.exists() or alias.is_symlink():
        if alias.is_symlink() or alias.is_file():
            alias.unlink()
        else:
            raise ValueError("任务里已有 input 目录，请先检查，避免覆盖。")
    report_dir = root / "report" / "P0001"
    report_dir.mkdir(parents=True, exist_ok=True)
    # 核心输出目录参数保证原图、原 JSON、基线与掩膜均不写回患者原件。
    previous = os.environ.get("US_BACKEND")
    os.environ["US_BACKEND"] = "medsam2"
    try:
        report = folder_pipeline.run_folder(source, report_dir, segment=True, label="mass",
                                            allow_external_write=True,
                                            segment_output_dir=root / "drafts")
        rp = report_dir / "report.json"
        report["source_dir"] = str(source)
        atomic_write_text(rp, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        candidates = []
        for c in report.get("no_twin", []):
            image = alias / Path(c).name
            found = localizer.predict_candidates(image, checkpoint, roi=next(
                (x.get("roi") for x in report.get("roi", []) if x.get("image") == Path(c).name), None))
            for j, candidate in enumerate(found):
                candidates.append({"id": f"m_{image.stem}_{j}", "image": str(image),
                                   **candidate, "state": "machine_candidate"})
        report["unprompted_candidates"] = candidates
        atomic_write_text(rp, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        pipeline_review.segment_unprompted(rp, "mass", allow_external_write=True,
                                           output_dir=root / "drafts")
        pipeline_review.segment_two_marks(rp, "mass", checkpoint=checkpoint,
                                         allow_external_write=True, output_dir=root / "drafts")
        return {"n_unprompted": len(candidates),
                "n_four_marks": len(report.get("four_marks_drafts", [])),
                "n_two_marks": len(report.get("two_marks_pending", []))}
    finally:
        if alias.is_symlink():
            alias.unlink()
        if previous is None:
            os.environ.pop("US_BACKEND", None)
        else:
            os.environ["US_BACKEND"] = previous


def clean_job_work(job_root: Path) -> None:
    """只移除任务自己的软链接；不跟随、不删源目录。"""
    alias = Path(job_root) / "work" / "input"
    if alias.is_symlink():
        alias.unlink()
    elif sys.platform == "win32" and alias.is_junction():
        alias.unlink()
