"""Exercise the Windows auto builder with synthetic sources and no downloads."""
import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

BUILDER = Path(__file__).resolve().parents[1] / "packaging/windows/build_auto.py"
SPEC = importlib.util.spec_from_file_location("windows_build_auto", BUILDER)
build_auto = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_auto)


@pytest.mark.parametrize("has_utils", [True, False])
def test_bundles_efficienttam_source(tmp_path, monkeypatch, has_utils):
    monkeypatch.setattr(build_auto, "ROOT", tmp_path)
    monkeypatch.setattr(build_auto.sys, "platform", "darwin")
    monkeypatch.setattr(build_auto.subprocess, "check_call", lambda *args, **kwargs: None)
    cache = tmp_path / "dist" / "windows-auto-cache"
    (cache / "wheels").mkdir(parents=True)
    with zipfile.ZipFile(cache / "python-embed.zip", "w") as archive:
        archive.writestr("python312._pth", "python312.zip\n")
    with zipfile.ZipFile(cache / "wheels" / "antlr4_python3_runtime-4.9.3-test.whl", "w"):
        pass

    model = tmp_path / "models/MedSAM2"
    utils = "efficient_track_anything/modeling/efficienttam_utils.py"
    files = [
        *(f"us_copilot_core/{name}" for name in build_auto.CORE_FILES),
        "scripts/review_app.py", "scripts/review_gallery.py",
        "packaging/windows/Start-US-Copilot.bat", "localizer.pth",
        "models/MedSAM2/sam2/__init__.py",
        "models/MedSAM2/checkpoints/MedSAM2_2411.pt",
        "models/MedSAM2/LICENSE", "models/MedSAM2/README.md",
    ]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    for name in ("__pycache__/cached.pyc", "loose.pyc", ".DS_Store"):
        path = model / "efficient_track_anything" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("ignored")
    if has_utils:
        (model / utils).parent.mkdir()
        (model / utils).write_text("class LayerNorm2d: pass")

    monkeypatch.setattr(sys, "argv", ["build_auto.py", "--localizer",
                                     str(tmp_path / "localizer.pth"), "--zip"])
    archive_path = tmp_path / "dist/US-Copilot-Windows-Auto.zip"
    if not has_utils:
        with pytest.raises(RuntimeError, match=r"efficienttam_utils\.py"):
            build_auto.main()
        assert not archive_path.exists()
        return

    build_auto.main()
    prefix = "US-Copilot-Windows-Auto/app/models/MedSAM2/"
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.read(prefix + utils) == b"class LayerNorm2d: pass"
        assert prefix + "sam2/__init__.py" in archive.namelist()
        for name in ("__pycache__/cached.pyc", "loose.pyc", ".DS_Store"):
            assert prefix + "efficient_track_anything/" + name not in archive.namelist()
