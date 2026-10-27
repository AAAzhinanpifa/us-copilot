"""us-tools MCP Server。

工具体纪律（架构规则 1）：只做 参数校验 → 调 core → 组装返回，≤15 行。
所有业务逻辑都在 us_copilot_core 里，删掉本文件 core 照样工作。

启动：python mcp_server/server.py（stdio 传输）
切换推理后端：环境变量 US_BACKEND=stub|medsam2
"""
import os
import sys
from pathlib import Path

try:
    from mcp.server import MCPServer as Server        # mcp >= 2.0
except ImportError:                                   # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from us_copilot_core import flywheel, infer, labelme_io, patients  # noqa: E402
from us_copilot_core import recycle as recycle_mod  # noqa: E402
from us_copilot_core import report as report_mod  # noqa: E402

ROOT = Path(os.environ.get("US_ROOT",
                           Path(__file__).resolve().parents[1] / "data" / "patients"))

mcp = Server("us-tools")


def _log(msg: str) -> None:
    # 铁律：stdio 传输下 stdout 是协议通道，日志必须走 stderr
    print(f"[us-tools] {msg}", file=sys.stderr)


@mcp.tool()
def list_patients(root: str | None = None) -> list[dict]:
    """列出全部患者：pid、图片数、有无报告、参照图数。任何标注任务先调它确认家底。"""
    return patients.list_patients(root or ROOT)


@mcp.tool()
def read_report(pid: str) -> dict:
    """解析患者 PDF 报告：全文、超声所见/诊断、参照图路径（ref_images 即传播参照集）。"""
    return report_mod.read_report(patients.safe_pid_dir(ROOT, pid))


@mcp.tool()
def preannotate(pid: str, box: list[float] | None = None,
                image: str | None = None) -> dict:
    """对单帧生成预标注掩膜（返回掩膜文件路径）。

    medsam2 后端必须给 box=[x1,y1,x2,y2]（报告 caliper 框，原图像素坐标），
    image 缺省=参照帧。注意：只做单帧分割——导出关键帧间隔大，
    逐帧传播实测会跟飞（2026-10-21），每张可标注图需各自给框。
    stub 后端无需 box，用于链路验证。首次推理含模型加载约 5s。
    """
    d = patients.safe_pid_dir(ROOT, pid)
    res = infer.predict_masks(image or _ref_image(d), d,
                              targets=[image] if image else None,
                              box=tuple(box) if box else None)
    _log(f"preannotate {pid}: {len(res)} 张, backend={infer.get_backend()}")
    return {"predictions": res, "n": len(res), "backend": infer.get_backend()}


def _ref_image(d) -> str:
    rep = report_mod.read_report(d)
    return rep["ref_images"][0]


@mcp.tool()
def save_annotation(pid: str, image: str,
                    polygons: list[list[list[float]]],
                    label: str = "lesion", overwrite: bool = False) -> str:
    """把多边形存成 labelme JSON（与图像同名同目录）。polygons 为 [[[x,y],...],...]，原图像素坐标。"""
    return labelme_io.save_annotation(patients.safe_pid_dir(ROOT, pid), image,
                                       polygons, label=label,
                                       overwrite=overwrite, ai_baseline=True)


@mcp.tool()
def log_correction(pid: str, image: str, before: str, after: str,
                   seconds: float | None = None) -> dict:
    """记录一次人工修正（before/after 为 labelme JSON 路径）。飞轮曲线的唯一数据来源。"""
    return recycle_mod.log_correction(patients.safe_pid_dir(ROOT, pid),
                                      image, before, after, seconds)


@mcp.tool()
def recycle(pid: str) -> dict:
    """批量回收：diff 该患者 _ai_original/ 与当前 JSON，把人改过的记账入回流库。人确认改完后调用。"""
    return recycle_mod.recycle(patients.safe_pid_dir(ROOT, pid))


@mcp.tool()
def get_uncertain_regions(mask_path: str, top_k: int = 3) -> list[dict]:
    """给定掩膜，返回最不确定的前 top_k 个区域（bbox+不确定度）。告诉标注者只需修哪几块。"""
    return infer.uncertainty_regions(mask_path, top_k)


@mcp.tool()
def flywheel_report(root: str | None = None) -> dict:
    """汇总回流库：患者内修正衰减序列（L1）+ 跨患者冷启动序列（L2，每患者第一笔）。"""
    return flywheel.build_curves(root or ROOT)


if __name__ == "__main__":
    mcp.run()
