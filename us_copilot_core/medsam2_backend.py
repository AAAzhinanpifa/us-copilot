"""MedSAM2 真模型后端（B 轨）。

路线：报告 caliper → 读出框 (box prompt, 原坐标 xyxy) → MedSAM2 框内分割 → 人修。
- lazy 加载：import 本模块不加载权重，首次 predict 才加载（MCP 工具启动快）。
- 设备自动选择：mps → cuda → cpu；MPS 首次推理失败自动回退 CPU。
- 输入：图像路径 + 框；输出：原分辨率 0/1 uint8 掩膜。
- 权重与代码均在 models/MedSAM2/，通过 sys.path 注入使用，不污染全局环境。
"""
from pathlib import Path

import numpy as np
from .review_image_io import imread as review_imread, imwrite as review_imwrite

_ROOT = Path(__file__).resolve().parents[1]
_MEDSAM2 = _ROOT / "models" / "MedSAM2"
_CFG = "configs/sam2.1_hiera_t512.yaml"
_CKPT = _MEDSAM2 / "checkpoints" / "MedSAM2_2411.pt"

# ImageNet 归一化（与官方 medsam2_infer_CT_lesion_npz_recist.py 一致）
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_predictor = None
_device = None


def _ensure():
    """加载 predictor（仅一次）。返回 (predictor, device)。"""
    global _predictor, _device
    if _predictor is not None:
        return _predictor, _device
    import sys

    import torch

    if str(_MEDSAM2) not in sys.path:
        sys.path.insert(0, str(_MEDSAM2))
    if torch.cuda.is_available():
        _device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        _device = "mps"
    else:
        _device = "cpu"
    from sam2.build_sam import build_sam2_video_predictor_npz

    _predictor = build_sam2_video_predictor_npz(_CFG, str(_CKPT), device=_device)
    return _predictor, _device


def _device_fallback_cpu():
    """MPS 推理失败时，重建为 CPU 的 predictor。"""
    global _predictor, _device
    from sam2.build_sam import build_sam2_video_predictor_npz

    _device = "cpu"
    _predictor = build_sam2_video_predictor_npz(_CFG, str(_CKPT), device=_device)
    return _predictor


def _load_tensor(paths) -> "np.ndarray":
    """读图 → RGB → resize 512x512 → /255 + ImageNet 归一化。返回 (D,3,512,512)。"""
    import cv2

    imgs = []
    for p in paths:
        bgr = review_imread(str(p))
        if bgr is None:
            raise FileNotFoundError(f"读图失败: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        x = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
        imgs.append(x)
    arr = np.stack(imgs)                      # (D,H,W,3)
    return arr.transpose(0, 3, 1, 2)          # (D,3,512,512)


def _postprocess(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    """模型输出统一为原分辨率 0/1 uint8。"""
    import cv2

    m = (mask > 0).astype(np.uint8)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m


def _to_mask(logits, h, w):
    """add_new_points_or_box / propagate 返回的 logits → 0/1 原分辨率掩膜。"""
    m = (logits[0] > 0.0).squeeze(0).float().cpu().numpy()  # (h,w)
    return _postprocess(m, h, w)


def predict_masks(image_path, boxes):
    """单帧多病灶 box prompt 分割：每个 box 一个病灶，返回与 boxes 一一对应的掩膜列表。

    boxes: 原坐标 [(x1, y1, x2, y2), ...]。
    每个病灶**独立推理**（各自 init_state），不共用 obj_id：多目标共用一个状态时
    SAM2 有互斥后处理（non_overlap），会把相连病灶互相切掉，而规范要求相连病灶
    各自完整、各画一个 polygon。图像只读取/预处理一次。
    返回 [0/1 uint8 掩膜（原分辨率）, ...]。
    """
    import cv2
    import torch

    img = review_imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"读图失败: {image_path}")
    h, w = img.shape[:2]
    tensor = torch.from_numpy(_load_tensor([str(image_path)]))

    def _run(predictor):
        out = []
        for box in boxes:
            state = predictor.init_state(tensor, h, w)
            _, _, logits = predictor.add_new_points_or_box(
                state, frame_idx=0, obj_id=1,
                box=torch.tensor(box, dtype=torch.float32),
            )
            out.append(_to_mask(logits, h, w))
        return out

    predictor, device = _ensure()
    try:
        return _run(predictor)
    except Exception:
        if device == "mps":
            return _run(_device_fallback_cpu())
        raise


def predict_mask(image_path, box, ref_image=None):
    """单帧单病灶 box prompt 分割（predict_masks 的单框便捷封装）。"""
    return predict_masks(image_path, [box])[0]


def propagate_masks(ref_image, box, target_paths):
    """参照帧给 box，MedSAM2 视频记忆传播到目标帧。

    ref 放 frame 0，targets 依次 frame 1..N（调用方应按扫查时间顺序排列）。
    返回 [掩膜...]，与 target_paths 一一对应（原分辨率 0/1 uint8）。
    """
    import cv2
    import torch

    paths = [str(ref_image)] + [str(p) for p in target_paths]
    h, w = review_imread(paths[0]).shape[:2]
    tensor = torch.from_numpy(_load_tensor(paths))

    def _run(predictor, device):
        state = predictor.init_state(tensor, h, w)
        predictor.add_new_points_or_box(
            state, frame_idx=0, obj_id=1,
            box=torch.tensor(box, dtype=torch.float32),
        )
        masks = {}
        for frame_idx, obj_ids, logits in predictor.propagate_in_video(state):
            if frame_idx == 0:
                continue
            masks[frame_idx] = _to_mask(logits, h, w)
        return [masks[i] for i in range(1, len(paths))]

    predictor, device = _ensure()
    try:
        return _run(predictor, device)
    except Exception:
        if device == "mps":
            return _run(_device_fallback_cpu(), "cpu")
        raise


def device_in_use() -> str:
    return _device or "未加载"
