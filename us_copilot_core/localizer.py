"""无医生提示图的病灶定位器接口：机器候选框，不替代最终人工审查。

公开乳腺超声数据训练的免提示分割模型可作为冷启动定位器；模型、阈值和
验证集指标都应随候选记录，不能把其他机型的指标当本院准确率。
"""
from pathlib import Path

import cv2
import numpy as np
from .review_image_io import imread as review_imread, imwrite as review_imwrite


def boxes_from_mask(mask: np.ndarray, score: float = 0.0, pad: float = 0.12,
                    min_area: int = 100, max_boxes: int = 2) -> list[dict]:
    """将免提示分割掩膜转成候选框；无有效连通块时返回空列表。

    score 是模型候选分数，不是经本院数据校准的置信度。
    """
    if mask.ndim != 2:
        raise ValueError("mask 必须是二维灰度图")
    h, w = mask.shape
    binary = (mask > 0).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates = []
    for x, y, bw, bh, area in stats[1:]:
        if area < min_area:
            continue
        px, py = int(round(bw * pad)), int(round(bh * pad))
        candidates.append({"box": [max(0, int(x) - px), max(0, int(y) - py),
                                   min(w, int(x + bw) + px), min(h, int(y + bh) + py)],
                           "score": float(score), "area_px": int(area),
                           "source": "machine_box"})
    candidates.sort(key=lambda c: (-c["area_px"], c["box"]))
    return candidates[:max_boxes]


def predict_candidates(image_path, checkpoint, *, device="auto", roi=None,
                       pad=0.12, threshold=0.5) -> list[dict]:
    """推理单张无提示图，返回机器候选；checkpoint 必须显式提供。

    本函数没有医学意义上的默认检测器：未提供训练过的定位器时应明确报错，
    不得用纹理椭圆或模板最高响应伪装成模型预测。
    """
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError("缺少已训练的病灶定位器权重；请先准备公开数据冷启动模型")
    import torch
    from .localizer_model import Localizer

    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    fmt = payload.get("format")
    image = review_imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"读不到候选图: {image_path}")
    h, w = image.shape[:2]
    if fmt == "localizer_mobilenetv3small_v1":
        size = int(payload.get("size", 256))
        model = Localizer().to(device)
        model.load_state_dict(payload["model"])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        x = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = torch.from_numpy((x - payload.get("mean", 0.5)) / payload.get("std", 0.25))[None, None].to(device)
    elif payload.get("args", {}).get("model") == "resunet":
        # 复用已有 BUSBRA/ResUNet 权重；encoder_weights=None 防止推理时联网。
        import segmentation_models_pytorch as smp
        args = payload["args"]
        size = int(args.get("img_size", 256))
        model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1).to(device)
        model.load_state_dict(payload["state"], strict=True)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = torch.from_numpy(x.transpose(2, 0, 1))[None].to(device)
    else:
        raise ValueError("不支持的定位器权重格式")
    model.eval()
    with torch.no_grad():
        probability = torch.sigmoid(model(x))[0]
        if probability.ndim == 3:
            probability = probability[0]
        probability = probability.cpu().numpy()
    probability = cv2.resize(probability, (w, h), interpolation=cv2.INTER_LINEAR)
    if roi is not None:
        x1, y1, x2, y2 = (int(v) for v in roi)
        outside = np.ones_like(probability, dtype=bool)
        outside[y1:y2, x1:x2] = False
        probability[outside] = 0.0
    # 阈值是冷启动默认值，需用独立验证集确定，不视为已校准置信度。
    mask = (probability >= threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    boxes = boxes_from_mask(mask, pad=pad, min_area=max(100, int(0.0005 * h * w)))
    peak = float(probability.max())
    for c in boxes:
        x1, y1, x2, y2 = c["box"]
        c["score"] = round(float(probability[y1:y2, x1:x2].mean()), 4)
        c["peak_score"] = round(peak, 4)
        c["source"] = "machine_box"
        c["threshold"] = threshold
    return boxes
