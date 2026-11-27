"""Mac 应用包装：生成的 .app 只调用现有命令，不带 --segment。"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "packaging" / "macos" / "build_app.sh"


def test_app_dry_run_calls_existing_commands(tmp_path):
    app = tmp_path / "US-Copilot.app"
    subprocess.check_call(
        ["bash", str(BUILD), "--python", sys.executable, "--out", str(app)],
        cwd=ROOT,
    )
    exe = app / "Contents" / "MacOS" / "us-copilot"
    plist = app / "Contents" / "Info.plist"
    assert exe.is_file() and os.access(exe, os.X_OK)
    subprocess.check_call(["plutil", "-lint", str(plist)])
    assert (app / "Contents" / "Resources" / "repo_root").read_text().strip() == str(ROOT)
    assert (app / "Contents" / "Resources" / "python").read_text().strip() == sys.executable

    folder = tmp_path / "case"
    env = os.environ.copy()
    env.update({
        "US_COPILOT_DRY_RUN": "1",
        "US_COPILOT_ACTION": "pipeline",
        "US_COPILOT_FOLDER": str(folder),
    })
    out = subprocess.check_output([str(exe)], env=env, text=True)
    assert "folder-pipeline" in out
    assert str(folder) in out
    assert "--segment" not in out
    assert "pipeline_review.py" in out
    assert "--root" in out
    assert "folder_pipeline" in out

    env["US_COPILOT_ACTION"] = "review"
    review = subprocess.check_output([str(exe)], env=env, text=True)
    assert "pipeline_review.py" in review
    assert "--segment" not in review
    assert " -m us_copilot_core.cli folder-pipeline" not in review

    env.pop("US_COPILOT_ACTION")
    home = subprocess.check_output([str(exe)], env=env, text=True)
    assert "app_home.py" in home
    assert "--segment" not in home
