"""千问点位探针的解析、放大回映和计数。不加载模型，不读真实影像。"""
import importlib.util
import json
from pathlib import Path
import unittest

from PIL import Image

from us_copilot_core import manual_truth

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "vlm_point_probe.py"
spec = importlib.util.spec_from_file_location("vlm_point_probe_tested", SCRIPT)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

SCORE_SCRIPT = ROOT / "scripts" / "score_caliper_points.py"
score_spec = importlib.util.spec_from_file_location("score_caliper_points_tested", SCORE_SCRIPT)
score = importlib.util.module_from_spec(score_spec)
score_spec.loader.exec_module(score)


class TestVlmPointProbe(unittest.TestCase):
    def test_same_ten_frames_as_rule_score(self):
        self.assertEqual(probe.ULTRASOUND, score.ULTRASOUND)

    def test_prompt_does_not_state_a_count(self):
        text = "\n".join((
            probe.prompt_for("full", 1024, 768),
            probe.prompt_for("zoom", 1934, 1414),
            probe.PROMPT_RETRY,
        ))
        for banned in ("四个", "4 个", "4个", "凑满4", "凑满 4", "four"):
            self.assertNotIn(banned, text.lower())
        self.assertIn("1000", probe.prompt_for("full", 1024, 768))
        self.assertIn("平行四边形", probe.prompt_for("full", 1024, 768))
        self.assertIn("不要换算回原图", probe.prompt_for("zoom", 100, 80))

    def test_points_json(self):
        parsed = probe.parse_points('{"points":[[10,20],[30,40]]}')
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["points"], [[10, 20], [30, 40]])

    def test_one_extra_nesting_is_unwrapped(self):
        parsed = probe.parse_points('{"points":[[[302,388],[542,622]]]}')
        self.assertEqual(parsed["points"], [[302, 388], [542, 622]])

    def test_fenced_and_trailing_text(self):
        parsed = probe.parse_points('说明如下：\n{"points":[[1,2]]}\n以上。')
        self.assertEqual(parsed["points"], [[1, 2]])

    def test_empty_is_valid(self):
        parsed = probe.parse_points('{"points":[]}')
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["points"], [])

    def test_previous_broken_object_stays_unparsed(self):
        broken = '{"markers":[{"x":585,227,"shape":"x"}]}'
        self.assertFalse(probe.parse_points(broken)["ok"])

    def test_malformed_elements_are_dropped(self):
        text = '{"points":[[1,2],"no",[true,1],[3,4]]}'
        parsed = probe.parse_points(text)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["points"], [[1, 2], [3, 4]])
        self.assertEqual(parsed["n_invalid"], 2)

    def test_copied_prompt_example_is_dropped(self):
        self.assertIn("[[120,340]]", probe.PROMPT_BODY)
        kept, dropped = probe.drop_example([[120, 340], [302, 388]])
        self.assertEqual(dropped, 1)
        self.assertEqual(kept, [[302, 388]])

    def test_grid_uses_qwen_1000_scale(self):
        converted = probe.grid_to_pixels([[302, 388], [542, 622], [1001, 0]], 1024, 768)
        self.assertEqual(converted["points"], [[309, 298], [555, 478]])
        self.assertEqual(converted["n_invalid"], 1)
        edge = probe.grid_to_pixels([[1000, 1000]], 1024, 768)
        self.assertEqual(edge["points"], [[1023, 767]])

    def test_zoom_maps_back_to_original_pixels(self):
        image = Image.new("RGB", (20, 16), "black")
        zoom, meta = probe.make_zoom(image, [2, 4, 10, 12])
        self.assertEqual(zoom.size, (16, 16))
        self.assertEqual(meta["origin"], [2, 4])
        mapped = probe.map_zoom_points([[0, 0], [15, 15], [100, 0]], meta["origin"], 2, 20, 16)
        self.assertEqual(mapped["points"], [[2, 4], [10, 12]])
        self.assertEqual(mapped["n_invalid"], 1)

    def test_dedupe_keeps_the_first_close_point(self):
        kept, dropped = probe.dedupe_points([[0, 0], [10, 0], [40, 0]])
        self.assertEqual(kept, [[0, 0], [40, 0]])
        self.assertEqual(dropped, 1)

    def test_summary_skips_unparsed_instead_of_calling_it_zero(self):
        records = [{"key": "P006/ref/ref_03.jpg", "human_points": [],
                    "views": {"full": {"parsed": False, "points": []},
                              "zoom": {"parsed": True, "points": [[5, 5]]}}}]
        rules = {"P006/ref/ref_03.jpg": {"n_detected": 0, "n_matched": 0,
                                         "n_missed": 0, "n_extra": 0, "roi": [0, 0, 8, 8]}}
        summary = probe.summarize(records, rules)
        self.assertIsNone(summary["images"][0]["full"]["n_detected"])
        self.assertEqual(summary["images"][0]["zoom"]["n_extra"], 1)
        self.assertEqual(summary["totals"]["full"]["n_unparsed"], 1)
        self.assertEqual(summary["totals"]["union"]["n_extra"], 1)
        self.assertTrue(summary["images"][0]["union"]["partial_parse"])

    def test_matcher_matches_core(self):
        human = [[0, 0], [100, 0], [50, 50]]
        detected = [[10, 0], [12, 1], [200, 0], [51, 60]]
        self.assertEqual(probe.match_points(human, detected, 15),
                         manual_truth.match_points(human, detected, 15))

    def test_extract_rejects_non_object(self):
        self.assertIsNone(probe.extract_json_object("[1, 2]"))
        self.assertIsNone(probe.extract_json_object("no braces"))


if __name__ == "__main__":
    unittest.main()
