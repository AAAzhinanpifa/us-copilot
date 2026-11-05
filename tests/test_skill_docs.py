"""Skill 文档与代码的一致性守卫。

这个项目的 Skill 曾经和代码脱节（描述还在讲"传播"、把写死的占位数当成不确定性、引用不存在的参数）。
Skill 是给 agent 读的"程序"，它说错了 agent 就会做错，所以让测试在漂移发生时就失败。
用法：python -m unittest discover -s tests -v
"""
import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / "skill" / "us-annotate"
sys.path.insert(0, str(ROOT))

from us_copilot_core import infer, labelme_io  # noqa: E402

SKILL = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
SPEC = (SKILL_DIR / "references" / "annotation-spec.md").read_text(encoding="utf-8")
ALL_MD = {p.relative_to(SKILL_DIR).as_posix(): p.read_text(encoding="utf-8")
          for p in SKILL_DIR.rglob("*.md")}


def _server_tools() -> dict:
    """用 MCP 内存客户端取真实的工具名 → 入参 schema。"""
    import anyio
    from mcp import Client

    with mock.patch.dict(os.environ, {"US_BACKEND": "stub"}):
        sys.path.insert(0, str(ROOT / "mcp_server"))
        sys.modules.pop("server", None)
        import server

        async def go():
            async with Client(server.mcp) as c:
                res = await c.list_tools()
                return {t.name: (getattr(t, "input_schema", None) or getattr(t, "inputSchema", {}))
                        for t in getattr(res, "tools", res)}
        return anyio.run(go)


TOOLS = _server_tools()


class TestFrontmatter(unittest.TestCase):
    def test_name_matches_directory_and_description_present(self):
        m = re.match(r"---\n(.*?)\n---\n", SKILL, re.S)
        self.assertIsNotNone(m, "SKILL.md 缺 frontmatter")
        fm = dict(line.split(":", 1) for line in m.group(1).splitlines() if ":" in line)
        self.assertEqual(fm["name"].strip(), SKILL_DIR.name)
        self.assertGreater(len(fm["description"].strip()), 40)

    def test_description_does_not_promise_propagation(self):
        m = re.match(r"---\n(.*?)\n---\n", SKILL, re.S)
        desc = m.group(1)
        self.assertNotIn("其余图", desc)           # 旧描述："按参照图把其余图的病灶标出来"
        self.assertIn("框", desc)


class TestToolReferences(unittest.TestCase):
    def test_every_referenced_tool_exists(self):
        for rel, text in ALL_MD.items():
            for name in re.findall(r"us-tools:([a-z_]+)", text):
                with self.subTest(doc=rel, tool=name):
                    self.assertIn(name, TOOLS)

    def test_core_flow_tools_are_mentioned(self):
        for name in ("list_patients", "read_report", "preannotate", "recycle", "flywheel_report"):
            with self.subTest(tool=name):
                self.assertIn(f"us-tools:{name}", SKILL)

    def test_preannotate_parameters_match_the_skill(self):
        props = set(TOOLS["preannotate"].get("properties", {}))
        self.assertEqual(props, {"pid", "lesions", "image", "overwrite"})
        for p in ("lesions", "image", "overwrite"):
            with self.subTest(param=p):
                self.assertIn(p, SKILL)
        self.assertNotIn("box=", SKILL.replace('"box":', ""), "旧接口 preannotate(box=...) 已删除")

    def test_rank_frames_is_documented_with_its_honest_limits(self):
        props = set(TOOLS["rank_frames"].get("properties", {}))
        self.assertEqual(props, {"pid", "ref_image", "box", "top_k", "group_id"})
        self.assertIn("us-tools:rank_frames", SKILL)
        self.assertIn("group_id", SKILL)
        for phrase in ("不是判定", "distinct", "逐帧翻", "确认"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, SKILL)
        self.assertNotRegex(SKILL, r"rank_frames[^\n]{0,40}(自动标|直接标)")

    def test_auto_caliper_status_machine_is_documented(self):
        self.assertIn("caliper_auto_screen", TOOLS)
        for phrase in ("machine_auto", "needs_review", "not_selected"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, SKILL)
        self.assertIn("confirmation_source=machine_auto", SKILL)
        self.assertRegex(SKILL, r"不是.{0,6}确定无医生提示")

    def test_qc_check_is_documented_and_runs_before_recycle(self):
        self.assertEqual(set(TOOLS["qc_check"].get("properties", {})), {"pid"})
        self.assertIn("us-tools:qc_check", SKILL)
        self.assertLess(SKILL.index("us-tools:qc_check"), SKILL.index("us-tools:recycle`（重复"))
        for phrase in ("没有真值验证", "疑似", "不等于标得对", "truncated"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, SKILL)

    def test_qc_codes_in_skill_exist_in_code(self):
        """Skill 提到的质控概念必须对应 qc.py 里真实存在的规则。"""
        from us_copilot_core import qc
        src = Path(qc.__file__).read_text(encoding="utf-8")
        for code in ("bad_label", "no_shapes", "tiny_shape", "huge_shape", "overlapping_shapes",
                     "duplicate_shape", "color_frame_annotated"):
            self.assertIn(f'"{code}"', src)

    def test_save_annotation_takes_labels_not_label(self):
        props = set(TOOLS["save_annotation"].get("properties", {}))
        self.assertIn("labels", props)
        self.assertNotIn("label", props)
        self.assertIn("labels", SKILL)

    def test_read_report_full_text_is_discouraged(self):
        self.assertIn("full_text", TOOLS["read_report"]["properties"])
        self.assertRegex(SKILL, r"不要.{0,6}full_text")

    def test_flywheel_fields_mentioned_exist_in_code(self):
        from us_copilot_core import flywheel
        out = flywheel.boundary_bias([])
        self.assertIn("by_label", out)
        for term in ("boundary_bias", "frac_expanded", "enough"):
            self.assertIn(term, SKILL)
        sample = flywheel.boundary_bias([{"v": 2, "lesions": [
            {"status": "matched", "label_after": "mass", "displacement_px": 1.0}]}])
        for key in ("mean_px", "frac_expanded", "enough"):
            self.assertIn(key, sample["by_label"]["mass"])


class TestSpecMatchesCode(unittest.TestCase):
    def test_labels_in_skill_and_spec_are_exactly_the_vocabulary(self):
        for text in (SKILL, SPEC):
            for label in labelme_io.LABELS:
                self.assertIn(f"`{label}`", text)
        # 文档里不应再把 lesion 当作可用 label
        for rel, text in ALL_MD.items():
            with self.subTest(doc=rel):
                self.assertNotRegex(text, r'"label"\s*:\s*"lesion"')
                self.assertNotRegex(text, r"label\s*=\s*lesion")

    def test_rules_from_agreed_spec_are_present(self):
        for phrase in ("淋巴结", "彩色", "相连病灶", "可疑外缘", "向外扩", "不要凭空估框"):
            with self.subTest(phrase=phrase):
                self.assertTrue(phrase in SKILL or phrase in SPEC, phrase)

    def test_box_rules_match_what_the_tool_enforces(self):
        # 文档说"越界/零面积会被拒"，代码必须真的拒绝
        from us_copilot_core import annotate
        for bad in ([0, 0, 0, 10], [10, 10, 5, 5], [-1, 0, 5, 5], [0, 0, 999, 5]):
            with self.subTest(box=bad), self.assertRaises(ValueError):
                annotate._check_box(bad, 100, 100, 0)
        self.assertIn("越界", SPEC)

    def test_stub_uncertainty_is_disclosed_while_it_is_a_stub(self):
        """get_uncertain_regions 还是占位时，Skill 必须说它是占位；换成真实现后这条会失败，提醒更新 Skill。"""
        is_stub = "stub" in (infer.uncertainty_regions.__doc__ or "").lower()
        if "get_uncertain_regions" in SKILL:
            self.assertEqual(is_stub, "占位" in SKILL,
                             "infer.uncertainty_regions 的实现状态与 SKILL.md 步骤 4 的说法不一致")
        if is_stub:
            self.assertIn("不是模型置信度", SKILL)
            self.assertIn("暂时不可用", SKILL)       # 40% 规则依赖真实不确定性

    def test_stub_note_and_actual_stub_output_agree(self):
        """Skill 说"不确定度是写死的数"——核对代码里确实如此，而不是随输入变化。"""
        import cv2
        import numpy as np
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            outs = []
            for r in (20, 40):
                m = np.zeros((100, 100), np.uint8)
                cv2.circle(m, (50, 50), r, 255, -1)
                p = Path(t) / f"m{r}.png"
                cv2.imwrite(str(p), m)
                outs.append([x["p_uncertain"] for x in infer.uncertainty_regions(str(p), 3)])
        self.assertEqual(outs[0], outs[1], "不确定度本应与输入无关（占位）；若不再相同，请更新 Skill 步骤 4")


class TestLinksAndScripts(unittest.TestCase):
    def test_relative_markdown_links_resolve(self):
        for rel, text in ALL_MD.items():
            base = (SKILL_DIR / rel).parent
            for target in re.findall(r"\]\((?!https?://|#)([^)#\s]+)", text):
                with self.subTest(doc=rel, link=target):
                    self.assertTrue((base / target).exists(), f"{rel} 链接指向不存在的 {target}")

    def test_selfcheck_script_exists_and_is_referenced(self):
        self.assertTrue((SKILL_DIR / "scripts" / "selfcheck.py").is_file())
        self.assertIn("scripts/selfcheck.py", SKILL)

    def test_branch_a_is_not_judged_by_json_presence(self):
        text = ALL_MD["references/report-parsing.md"]
        self.assertIn("不要", text)
        self.assertIn("_ai_original", text)      # 说明 ref/*.json 可能是 AI 自己写的


if __name__ == "__main__":
    unittest.main()
