"""终审所需的最小图像 I/O；Windows 中文路径也能读写。

仅在轻量终审/绿色版使用，避免改变其他流水线的 OpenCV 行为。
"""
from pathlib import Path

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    """优先 OpenCV；只有非 ASCII 路径失败时才走字节解码，保持原失败语义。"""
    path = Path(path)
    image = cv2.imread(str(path), flags)
    if image is not None:
        return image
    try:
        str(path).encode("ascii")
        return None
    except UnicodeEncodeError:
        pass
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path, image, params=None):
    """优先 OpenCV；只有非 ASCII 路径失败时才走内存编码写字节。"""
    path = Path(path)
    if cv2.imwrite(str(path), image, params or []):
        return True
    try:
        str(path).encode("ascii")
        return False
    except UnicodeEncodeError:
        pass
    suffix = path.suffix or ".jpg"
    ok, buffer = cv2.imencode(suffix, image, params or [])
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer.tofile(str(path))
    return True
