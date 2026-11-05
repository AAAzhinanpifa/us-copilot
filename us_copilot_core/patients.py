"""患者目录探测。"""
from pathlib import Path


def list_patients(root: str | Path) -> list[dict]:
    """扫描患者根目录，返回每个患者的家底：pid、图片数、有无报告、参照图数。"""
    base = Path(root).expanduser()
    out = []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        if d.name.startswith(("_", ".")):
            continue
        jpgs = sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
        report = next(iter(d.glob("*.pdf")), None)
        from . import reference
        refs = reference.reference_images(d)
        out.append({
            "pid": d.name,
            "n_images": len(jpgs),
            "has_report": report is not None,
            "n_ref": len(refs),
            "path": str(d.resolve()),
        })
    return out


def safe_pid_dir(root: str | Path, pid: str) -> Path:
    """解析 pid 并防路径穿越。"""
    root_r = Path(root).expanduser().resolve()
    if not isinstance(pid, str) or not pid or Path(pid).name != pid or pid in (".", ".."):
        raise ValueError("pid 必须是患者目录名")
    d = (root_r / pid).resolve()
    if not d.is_relative_to(root_r) or d == root_r:
        raise ValueError(f"pid 越界: {pid}")
    if not d.is_dir():
        raise FileNotFoundError(f"患者不存在: {pid}")
    return d
