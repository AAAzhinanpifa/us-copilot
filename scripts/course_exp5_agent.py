"""实验 5 课程专用编排器：一个「感知—规划—执行—反思」循环的最小 Agent。

它是 US-Copilot 的一个**可插拔适配器**，与 MCP / Skill / CLI 平级：
  - 不改 core / MCP / Skill 任何一行；只调用实验 3 暴露的 MCP 工具。
  - 判断归人（项目铁律）：不自己估框、不把自动结果当"人工修正"记账、
    遇到无参照 / 缺框 / 报告不符 / qc 报错 就停下问人，而不是硬跑。

反思由确定性规则驱动（qc_check 结果 + 患者状态），不引入 LLM 决策。

用法（本机、合成患者）：
  $PY scripts/course_exp5_agent.py --pid P002              # case-2：无参照 → 前置停
  $PY scripts/course_exp5_agent.py --pid P003              # 已有真实修正 → 保护性停下
  $PY scripts/course_exp5_agent.py --pid P003 --box 60,420,240,540 --image .../ref_01.jpg
  $PY scripts/course_exp5_agent.py --pid P003 --no-box     # case-5：缺框 → 向用户要框

每次运行把完整运行日志写到 data/_qc/exp5_agent/run_<时间戳>/log.json + log.txt。
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mcp_server"))
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
from mcp import Client  # noqa: E402


# --------------------------------------------------------------------------
# 日志：每步入参/出参摘要/耗时/走了哪个分支、为什么
# --------------------------------------------------------------------------
class RunLog:
    def __init__(self, goal, pid, box, image):
        self.rec = {
            "goal": goal, "pid": pid, "box_given": box is not None, "image": image,
            "agent": "course_exp5_agent", "design": "感知→规划→执行→反思 循环",
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "steps": [], "branches": [], "outcome": None,
        }
        self.lines = []

    def step(self, phase, tool, args, result, secs, note=""):
        e = {"n": len(self.rec["steps"]) + 1, "phase": phase, "tool": tool,
             "args": args, "result_summary": _brief(result), "seconds": round(secs, 3),
             "note": note, "ts": time.strftime("%H:%M:%S")}
        self.rec["steps"].append(e)
        line = (f"[{e['n']:02d}] {phase:<4} {tool or '-':<16} "
                f"{e['seconds']:>6.2f}s  {e['result_summary']}" + (f"  | {note}" if note else ""))
        self.lines.append(line)
        print(line)

    def branch(self, name, reason):
        self.rec["branches"].append({"branch": name, "reason": reason})
        line = f"  → 分支 {name}：{reason}"
        self.lines.append(line)
        print(line)

    def done(self, outcome):
        self.rec["outcome"] = outcome
        line = f"结局：{outcome}"
        self.lines.append(line)
        print(line)

    def save(self):
        d = ROOT / "data" / "_qc" / "exp5_agent" / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "log.json").write_text(json.dumps(self.rec, ensure_ascii=False, indent=2), encoding="utf-8")
        (d / "log.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return d


def _brief(r, n=140):
    s = json.dumps(r, ensure_ascii=False) if not isinstance(r, str) else r
    return (s[:n] + "…") if len(s) > n else s


# --------------------------------------------------------------------------
# Agent：一个循环，根据状态决定下一步
# --------------------------------------------------------------------------
class Agent:
    def __init__(self, client, log, pid, box, image):
        self.c, self.log, self.pid, self.box, self.image = client, log, pid, box, image
        self.state = "perceive"   # perceive → plan → act → reflect → done

    async def call(self, tool, args):
        t = time.time()
        r = await self.c.call_tool(tool, args)
        payload = getattr(r, "structured_content", None)
        val = payload.get("result") if isinstance(payload, dict) and "result" in payload else payload
        if val is None:  # 某些工具只回 text content
            try:
                val = json.loads(r.content[0].text) if r.content else str(r)
            except Exception:
                val = str(r)
        self.log.step(self.state, tool, args, val, time.time() - t)
        return val

    async def run(self):
        # ---- 感知 ----
        self.state = "perceive"
        patients = await self.call("list_patients", {})
        me = next((p for p in patients if p["pid"] == self.pid), None)
        if me is None:
            self.log.branch("unknown_pid", f"{self.pid} 不在患者列表")
            self.log.done(f"停：{self.pid} 不存在")
            return
        if not me["has_report"]:
            self.log.branch("no_report", "无 PDF 报告")
            self.log.done("停：无报告，无法判断病灶")
            return
        if me["n_ref"] == 0:
            self.log.branch("no_reference", "n_ref=0 报告内无可解析参照图（实验4 case-2）")
            self.log.done("停：无参照图，这不是框内分割任务，请问人路线")
            return

        report = await self.call("read_report", {"pid": self.pid})

        # ---- 规划 ----
        self.state = "plan"
        plan = ["读报告确认病灶", "确定标注目标帧", "确认 caliper 框（人给）",
                "preannotate 预标注", "qc_check 质控", "recycle 回收（仅当有人工修正）"]
        self.log.step("plan", None, {"goal": f"标完 {self.pid} 并自检"}, plan, 0.0,
                      note=f"据感知拆 {len(plan)} 步；n_ref={me['n_ref']}, n_images={me['n_images']}")

        # ---- 执行：确定目标帧 ----
        self.state = "act"
        target = self.image or (report["ref_images"][0] if report.get("ref_images") else None)
        if target is None:
            self.log.branch("no_target", "没有可标的帧")
            self.log.done("停：无目标帧")
            return
        target = Path(target)
        out_json = target.with_suffix(".json")
        baseline = out_json.parent / "_ai_original" / out_json.name
        already_annotated = out_json.exists()

        # 安全闸：该帧已有人工修正 → 保护性停下，不覆盖、不重记
        if already_annotated and baseline.exists():
            self.log.branch("already_corrected",
                            f"{target.name} 已有标注 + AI 基线，可能含人工修正；"
                            "主链要求判断归人，不自动覆盖（保护已有劳动）")
            self.log.done(f"停：{target.name} 已有标注（含可能的人工修正）。"
                          "如需重跑请先 recycle 并显式 overwrite，本 agent 不擅动。")
            return

        # 缺框分支（实验4 case-5）
        if self.box is None:
            self.log.branch("missing_box", "未提供 caliper 框（实验4 case-5）")
            self.log.done(f"停：要向用户要 {target.name} 的 caliper 框，不自己估框")
            return

        # ---- 执行：预标注 ----
        r = await self.call("preannotate", {
            "pid": self.pid, "image": str(target),
            "lesions": [{"label": "mass", "box": self.box}]})
        if r.get("status") == "empty_mask":
            self.log.branch("empty_mask", "模型没分出轮廓")
            self.log.done("停：empty_mask，未写盘，留人工补画")
            return

        # ---- 反思：质控 ----
        self.state = "reflect"
        qc = await self.call("qc_check", {"pid": self.pid})
        if qc.get("n_errors", 0) > 0:
            self.log.branch("qc_error", f"qc 发现 {qc['n_errors']} 个错误，不回收")
            self.log.done(f"停：qc 报错（{qc.get('by_code')}），需人修后再回收")
            return
        self.log.branch("qc_pass", f"qc 通过（0 错 {qc.get('n_warnings', 0)} 提醒）")

        # ---- 反思：是否有人工修正可回收 ----
        rec = await self.call("recycle", {"pid": self.pid})
        self.log.branch("recycle_result", f"回收 {rec.get('n', 0)} 条新修正，"
                        f"{rec.get('n_already_recycled', 0)} 条此前已回收")

        fw = await self.call("flywheel_report", {})
        self.log.done(f"完成：{target.name} 预标注+质控+回收闭环。"
                      f"当前修正量 {fw.get('within_patient', {}).get(self.pid)}；"
                      "注意：自动预标注本身不算人工修正，省时需真人 labelme 复核。")


async def main():
    ap = argparse.ArgumentParser(description="实验5：感知—规划—执行—反思 循环的最小 Agent")
    ap.add_argument("--pid", default="P003", help="目标患者（建议只用合成 P002/P003）")
    ap.add_argument("--box", help="caliper 框 x1,y1,x2,y2（人给；不给则走缺框分支）")
    ap.add_argument("--no-box", action="store_true", help="显式不给框，演示 case-5")
    ap.add_argument("--image", help="目标帧路径（缺省=报告参照帧）")
    a = ap.parse_args()
    box = None if a.no_box or not a.box else [float(v) for v in a.box.split(",")]

    goal = f"把 {a.pid} 的病灶标完并自检"
    print(f"目标：{goal}  |  box={'未提供' if box is None else box}\n" + "-" * 60)
    log = RunLog(goal, a.pid, box, a.image)
    async with Client(server.mcp) as client:
        await Agent(client, log, a.pid, box, a.image).run()
    d = log.save()
    print("-" * 60 + f"\n完整日志已写入：{d}")


if __name__ == "__main__":
    asyncio.run(main())
