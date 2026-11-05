"""本机 VLM 独立推理入口；不训练、不分割、不改患者标注。

使用项目 .venv-vlm/bin/python 执行。--smoke 只生成并查看合成图。
实际图片输出是未经复核的模型文本，不是可靠检测框或人工真值。
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
MODEL_REVISION = "2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b"
DEFAULT_MODEL = ROOT / "models" / "Qwen3-VL-4B-Instruct-4bit"
SMOKE_PROMPT = (
    "This is a synthetic test graphic, not a medical scan. "
    "Inspect only the grey rectangular panel, ignoring letters outside it. "
    "Count the cyan plus-shaped markers. Return only JSON with keys "
    '"marker_count" (integer), "marker_shape" (string), and "marker_color" (string).'
)


def configure_offline() -> None:
    """禁用下载与统计；模型/图片都必须已在本机。"""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["HF_HOME"] = str(ROOT / "models" / ".hf-cache")


def local_file(value: str | Path, *, directory: bool = False) -> Path:
    if "://" in str(value):
        raise ValueError("只接受本机路径，不接受远程URL")
    p = Path(value).expanduser().resolve()
    if not (p.is_dir() if directory else p.is_file()):
        raise FileNotFoundError("本机输入路径不存在或类型不符")
    return p


def save_new_json(path: Path, data: dict) -> None:
    """不覆盖任何现有文件；调用方需保证父目录已存在。"""
    if not path.parent.is_dir():
        raise FileNotFoundError("输出父目录不存在")
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def parse_json_reply(text: str) -> dict | None:
    value = text.strip()
    if value.startswith("```") and value.endswith("```"):
        lines = value.splitlines()
        value = "\n".join(lines[1:-1])
    try:
        result = json.loads(value)
    except (ValueError, TypeError):
        return None
    return result if isinstance(result, dict) else None


def make_smoke_image(directory: Path) -> Path:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (512, 384), "black")
    draw = ImageDraw.Draw(img)
    draw.rectangle((64, 48, 448, 344), fill=(88, 88, 88))
    draw.text((72, 12), "SYNTHETIC TEST    A + X", fill="white")
    draw.text((465, 110), "A", fill=(0, 240, 240))
    for x, y in ((256, 110), (150, 196), (362, 196), (256, 282)):
        draw.line((x - 12, y, x + 12, y), fill=(0, 240, 240), width=4)
        draw.line((x, y - 12, x, y + 12), fill=(0, 240, 240), width=4)
    path = directory / "synthetic_markers.png"
    if path.exists():
        raise FileExistsError("合成图已存在，不覆盖")
    img.save(path)
    return path


def infer(model_dir: Path, image_path: Path, prompt: str, max_tokens: int) -> dict:
    configure_offline()
    from PIL import Image
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal设备不可用，本机部署未通过")
    started = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        model, processor = load(str(model_dir), trust_remote_code=False)
        load_seconds = time.perf_counter() - started
        formatted = apply_chat_template(
            processor, model.config, prompt, num_images=1
        )
        generated_at = time.perf_counter()
        # 解码为PIL对象后传入：推理过程中不把图片路径当URL处理。
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        result = generate(
            model, processor, formatted, image=image,
            max_tokens=max_tokens, temperature=0.0, verbose=False,
        )
    text = result.text if hasattr(result, "text") else str(result)
    metadata = {
        "status": "unreviewed",
        "is_ground_truth": False,
        "model_id": MODEL_ID if model_dir == DEFAULT_MODEL.resolve() else "custom_local",
        "revision": MODEL_REVISION if model_dir == DEFAULT_MODEL.resolve() else None,
        "image_size": list(image.size),
        "output_text": text,
        "parsed_json": parse_json_reply(text),
        "load_seconds": round(load_seconds, 3),
        "generation_seconds": round(time.perf_counter() - generated_at, 3),
        "peak_mlx_memory_gb": round(mx.get_peak_memory() / 1e9, 3),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("mlx-vlm", "mlx", "transformers", "Pillow")},
        "note": "本机原始模型输出；无坐标验证、无自动通过，不是人工真值。",
    }
    for field in ("generation_tokens", "generation_tps", "prompt_tokens", "prompt_tps"):
        value = getattr(result, field, None)
        if value is not None:
            metadata[field] = round(float(value), 3)
    return metadata


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke", action="store_true", help="只用合成图验证部署")
    source.add_argument("--image", help="本机单张图片路径，不接受URL")
    parser.add_argument("--prompt", help="图片处理要求，不执行模型返回的指令")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="已下载的本机模型目录")
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--output", help="新JSON路径；父目录须存在，禁止覆盖")
    args = parser.parse_args(argv)
    if not 1 <= args.max_tokens <= 1024:
        parser.error("--max-tokens须为1至1024")
    if not args.smoke and not args.prompt:
        parser.error("--image必须同时提供--prompt")
    if args.smoke and args.prompt:
        parser.error("--smoke使用固定合成测试提示，不接受--prompt")
    try:
        model = local_file(args.model, directory=True)
        output = Path(args.output).expanduser().resolve() if args.output else None
        if output and (output.exists() or not output.parent.is_dir()):
            raise ValueError("输出已存在或父目录不存在；请指定新路径")
        if args.smoke:
            base = ROOT / "data" / "_qc" / "vlm_smoke"
            if not base.exists():
                base.mkdir(parents=True)
            directory = base / (datetime.now().strftime("run_%Y%m%d_%H%M%S_") + uuid4().hex[:6])
            directory.mkdir()
            image = make_smoke_image(directory)
            output = output or directory / "result.json"
            prompt = SMOKE_PROMPT
        else:
            image = local_file(args.image)
            prompt = args.prompt
        result = infer(model, image, prompt, args.max_tokens)
        if args.smoke:
            answer = result["parsed_json"] or {}
            result["synthetic_expected_marker_count"] = 4
            result["synthetic_count_matches"] = (
                type(answer.get("marker_count")) is int and answer["marker_count"] == 4
            )
            result["note"] = (
                "仅为合成图加载/推理冒烟，不是医学图像检测验收。"
                "部署能运行与真实点位/框准确是两回事。"
            )
        if output:
            save_new_json(output, result)
            print(json.dumps({"result_path": str(output), "status": result["status"]}, ensure_ascii=False))
        else:
            # 可能包含敏感图像描述，输出仅供本机查看，不得截图或外传。
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"本机VLM调用失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
