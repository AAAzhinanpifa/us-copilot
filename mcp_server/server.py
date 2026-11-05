"""us-tools MCP Server。

工具体纪律（架构规则 1）：只做 参数校验 → 调 core → 组装返回，≤15 行。
所有业务逻辑都在 us_copilot_core 里，删掉本文件 core 照样工作。

启动：python mcp_server/server.py（stdio 传输）
切换推理后端：环境变量 US_BACKEND=stub|medsam2
"""
import functools
import os
import sys
from pathlib import Path

try:
    from mcp.server import MCPServer as Server        # mcp >= 2.0
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:                                   # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server
    from mcp.server.fastmcp.exceptions import ToolError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from us_copilot_core import annotate, flywheel, infer, labelme_io, patients, qc, reference  # noqa: E402
from us_copilot_core import recycle as recycle_mod  # noqa: E402
from us_copilot_core import report as report_mod  # noqa: E402

ROOT = Path(os.environ.get("US_ROOT",
                           Path(__file__).resolve().parents[1] / "data" / "patients"))

mcp = Server("us-tools")


def _log(msg: str) -> None:
    # 铁律：stdio 传输下 stdout 是协议通道，日志必须走 stderr
    print(f"[us-tools] {msg}", file=sys.stderr)


def tool(fn):
    """注册工具；core 的预期业务错误转成 ToolError（SDK 会把其他异常的原因藏掉，模型就不知道该停手）。"""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, FileExistsError, FileNotFoundError) as e:
            raise ToolError(str(e)) from e
    return mcp.tool()(wrapper)


@tool
def list_patients(root: str | None = None) -> list[dict]:
    """列出全部患者：pid、图片数、有无报告、参照图数。任何标注任务先调它确认家底。"""
    return patients.list_patients(root or ROOT)


@tool
def read_report(pid: str, full_text: bool = False) -> dict:
    """解析患者 PDF 报告摘要：超声所见/诊断、参照图路径（ref_images 即参照集）、病灶关键词。

    full_text=True 才回全文（含患者身份信息，禁止截图/外传），一般不需要。
    """
    return report_mod.read_report(patients.safe_pid_dir(ROOT, pid), full_text=full_text)


@tool
def preannotate(pid: str, lesions: list[dict], image: str | None = None,
                overwrite: bool = False) -> dict:
    """对单帧预标注并直接写成 labelme JSON（含 AI 基线备份），返回 json_path 与逐病灶结果。

    lesions=[{"label": "mass", "box": [x1,y1,x2,y2]}, ...]：一个元素一个病灶，各出一个
    独立 polygon（相连病灶也各画各的）。label 必须是 mass/cystic/mixed，无缺省值；
    box 为报告 caliper 框（原图像素坐标），medsam2 后端每个病灶都必须给。
    image 缺省=参照帧。只做单帧分割——导出关键帧间隔大，逐帧传播实测会跟飞。
    患者无参照图（n_ref=0）会报错，此时停手问人。已有 JSON 默认不覆盖（可能含人工修正）。
    status=saved 全部出轮廓；partial 部分没出（empty_lesions 列出，需人补画）；
    empty_mask 全部没出、未写盘。stub 后端可省 box，仅用于链路验证。首次推理约 5s。
    """
    r = annotate.preannotate(patients.safe_pid_dir(ROOT, pid), lesions=lesions,
                             image=image, overwrite=overwrite)
    _log(f"preannotate {pid}: {r['status']}, {r['n_shapes']} shapes, backend={r['backend']}")
    return r


@tool
def rank_frames(pid: str, ref_image: str | None = None, box: list[float] | None = None,
                top_k: int = 12, group_id: str | None = None) -> dict:
    """路线 B 排序辅助：以参照帧上的病灶为模板，给该患者其余帧按外观相似度排序，帮人从高往低翻。

    box 缺省必须先本机 ref-review：人工选提示图、确认超声有效区域及每组四点。
    多张已选图要指定 ref_image，多测量组要指定 group_id（如 G1）。未确认不自动检测或拼框。
    box_source=caliper 为人工确认的机器点框，human_corrected 表示人改点；均不是独立真值。
    人工显式 box（原图像素坐标）可独立使用。不写任何文件。
    **只是排序，不是判定**：高分≠有病灶，低分也≠没病灶（换切面会低），是否标、是否跳过由人定。
    distinct=false 表示分数近乎平坦、排序没有参考价值，要如实告诉用户并让人逐帧翻。
    minutes 是按分钟聚合的分数（同一分钟≈同一扫查目标）；n_same_as_ref 是与模板同图而被排除的帧数。
    """
    r = annotate.suggest_frames(patients.safe_pid_dir(ROOT, pid), ref_image=ref_image,
                                box=box, top_k=top_k, group_id=group_id)
    _log(f"rank_frames {pid}: box_source={r['box_source']}, distinct={r['distinct']}, gap={r['gap']}")
    return r


@tool
def save_annotation(pid: str, image: str,
                    polygons: list[list[list[float]]], labels: list[str],
                    overwrite: bool = False) -> str:
    """把多边形存成 labelme JSON（与图像同名同目录）。

    polygons 为 [[[x,y],...],...]，原图像素坐标；labels 与 polygons 一一对应，
    每个取自 mass/cystic/mixed，无缺省值。
    """
    return labelme_io.save_annotation(patients.safe_pid_dir(ROOT, pid), image,
                                       polygons, labels=labels, overwrite=overwrite,
                                       ai_baseline=True, allowed_labels=labelme_io.LABELS)


@tool
def caliper_auto_screen(pid: str, extract: bool = True) -> dict:
    """PDF 候选图自动选图/选框（只读评估，不写人工确认字段，不覆盖标注）。

    返回每张图 status=machine_auto|needs_review|not_selected 与框/点/原因。
    machine_auto 的 confirmation_source 仅为机器通过，不是人工已确认，也不是独立真值。
    not_selected=未检出，不是确定无医生提示。阈值未校准。大批量交付请用本机 CLI caliper-auto。
    """
    r = reference.auto_process_patient(patients.safe_pid_dir(ROOT, pid), extract=extract)
    _log(f"caliper_auto_screen {pid}: {r['counts']}")
    # 不回传整图像素；结果已含路径与坐标。
    return r


@tool
def qc_check(pid: str) -> dict:
    """规则质控（只读，不改文件）：人改完、recycle 之前调用。

    error=JSON 损坏/坐标越界/label 不在词表；warning=没有 shape、病灶过小或过大、两个多边形重叠
    （相连病灶应人工切开）、几乎重合、标注落在疑似彩色帧上。color_candidates 是**疑似**彩色多普勒帧
    （按彩色像素占比排序；启发式未经真值验证，只能当提示，是否彩色由人确认）。
    只查机械可判的规范违例，不判断临床对错，也不保证"没问题=标得对"。
    """
    r = qc.qc_patient(patients.safe_pid_dir(ROOT, pid))
    _log(f"qc_check {pid}: errors={r['n_errors']} warnings={r['n_warnings']}")
    return r


@tool
def log_correction(pid: str, image: str, before: str, after: str,
                   seconds: float | None = None) -> dict:
    """记录一次人工修正（before/after 为 labelme JSON 路径）。飞轮曲线的唯一数据来源。"""
    return recycle_mod.log_correction(patients.safe_pid_dir(ROOT, pid),
                                      image, before, after, seconds)


@tool
def recycle(pid: str) -> dict:
    """批量回收：diff 该患者 _ai_original/ 与当前 JSON，把人改过的记账入回流库。人确认改完后调用。"""
    return recycle_mod.recycle(patients.safe_pid_dir(ROOT, pid))


@tool
def get_uncertain_regions(mask_path: str, top_k: int = 3) -> list[dict]:
    """给定掩膜，返回最不确定的前 top_k 个区域（bbox+不确定度）。告诉标注者只需修哪几块。"""
    return infer.uncertainty_regions(mask_path, top_k)


@tool
def flywheel_report(root: str | None = None) -> dict:
    """汇总回流库：患者内修正衰减序列（L1）+ 跨患者冷启动序列（L2，每患者第一笔）
    + boundary_bias（按 label 的带符号边界位移：正=人向外扩；enough=false 时样本不足，只能当线索）。"""
    return flywheel.build_curves(root or ROOT)


if __name__ == "__main__":
    mcp.run()
