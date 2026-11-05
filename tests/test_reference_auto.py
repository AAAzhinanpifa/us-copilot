"""自动选图/选框状态机：machine_auto / needs_review / not_selected。合成数据。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import caliper, reference  # noqa: E402


def _blank(w=640, h=480, value=40):
    return np.full((h, w, 3), value, np.uint8)


def _draw_cross(image, cx, cy, radius=10, thickness=2, style="x", value=230, gap=0):
    directions = ((-1, 0), (1, 0), (0, -1), (0, 1)) if style == "+" else (
        (-1, -1), (1, -1), (-1, 1), (1, 1))
    if np.isscalar(value):
        value = (int(value),) * 3
    for dx, dy in directions:
        cv2.line(image, (cx + dx * gap, cy + dy * gap),
                 (cx + dx * radius, cy + dy * radius), value, thickness)


def _ultrasound_scene(w=640, h=480):
    """模拟：顶部信息栏 + 左右黑边 + 中央纹理区，可选十字。"""
    img = np.zeros((h, w, 3), np.uint8)
    img[:40] = (30, 30, 30)
    cv2.putText(img, "INFO BAR AAAA", (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 10), 1)
    # 中央超声区
    rng = np.random.default_rng(3)
    field = np.clip(rng.normal(90, 25, (h - 80, w - 120)), 0, 255).astype(np.uint8)
    img[50:h - 30, 60:w - 60] = cv2.merge([field, field, field])
    return img


class TestSuggestGroups(unittest.TestCase):
    def test_four_points_unique(self):
        pts = [(10, 20), (40, 20), (10, 50), (40, 50)]
        r = caliper.suggest_groups(pts)
        self.assertTrue(r["unique"])
        self.assertEqual(len(r["groups"]), 1)
        self.assertEqual(r["boxes"], [(10, 20, 40, 50)])

    def test_four_mid_side_axis_endpoints_unique(self):
        # 长短径端点落在边中点，不是四角
        pts = [(100, 200), (300, 200), (200, 100), (200, 300)]
        r = caliper.suggest_groups(pts)
        self.assertTrue(r["unique"])
        self.assertEqual(r["boxes"], [(100, 100, 300, 300)])

    def test_three_points_not_multiple(self):
        r = caliper.suggest_groups([(10, 20), (40, 20), (10, 50)])
        self.assertFalse(r["unique"])
        self.assertEqual(r["reason"], "count_not_multiple_of_4")

    def test_two_separated_rectangles_unique(self):
        a = [(10, 20), (40, 20), (10, 50), (40, 50)]
        b = [(200, 20), (240, 20), (200, 60), (240, 60)]
        r = caliper.suggest_groups(a + b)
        self.assertTrue(r["unique"])
        self.assertEqual(len(r["groups"]), 2)

    def test_eight_collinear_ambiguous_or_invalid(self):
        # 共线/退化：不应自动拼出合法框
        pts = [(10 + 20 * i, 50) for i in range(8)]
        r = caliper.suggest_groups(pts)
        self.assertFalse(r["unique"])

    def test_no_top4_padding(self):
        # 5 个点时即使有完美四点子集，也不能悄悄丢掉第 5 个凑组
        pts = [(10, 20), (40, 20), (10, 50), (40, 50), (100, 100)]
        r = caliper.suggest_groups(pts)
        self.assertFalse(r["unique"])
        self.assertEqual(r["reason"], "count_not_multiple_of_4")


class TestAutoEvaluate(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name) / "P9"
        self.d.mkdir()
        (self.d / "_ref_candidates").mkdir()

    def tearDown(self):
        self._t.cleanup()

    def _save(self, name, img):
        p = self.d / "_ref_candidates" / name
        self.assertTrue(cv2.imwrite(str(p), img))
        return p

    def test_machine_auto_on_clear_four_points(self):
        img = _ultrasound_scene()
        for pt in [(180, 160), (320, 160), (180, 280), (320, 280)]:
            _draw_cross(img, *pt, radius=12, gap=3)
        self._save("ok.jpg", img)
        r = reference.auto_evaluate_image(self.d, "_ref_candidates/ok.jpg")
        self.assertEqual(r["status"], "machine_auto")
        self.assertEqual(r["confirmation_source"], "machine_auto")
        self.assertEqual(len(r["boxes"]), 1)
        self.assertFalse(r["is_ground_truth"])
        # 不得写人工确认字段到配置文件
        self.assertFalse((self.d / reference.REVIEW_FILE).exists())

    def test_mixed_styles_still_auto(self):
        img = _ultrasound_scene()
        pts = [(170, 150), (340, 150), (170, 300), (340, 300)]
        _draw_cross(img, *pts[0], radius=10)
        _draw_cross(img, *pts[1], radius=12, style="+", value=(180, 190, 10))
        _draw_cross(img, *pts[2], radius=12, gap=5)
        _draw_cross(img, *pts[3], radius=10, style="+", value=(170, 180, 10), gap=0)
        self._save("mix.jpg", img)
        r = reference.auto_evaluate_image(self.d, "_ref_candidates/mix.jpg")
        self.assertEqual(r["status"], "machine_auto")
        styles = {d["style"] for d in r["detections"]}
        self.assertTrue(styles >= {"x", "+"} or r["n"] == 4)

    def test_zero_crosses_not_selected(self):
        img = _ultrasound_scene()
        self._save("empty.jpg", img)
        r = reference.auto_evaluate_image(self.d, "_ref_candidates/empty.jpg")
        self.assertEqual(r["status"], "not_selected")
        self.assertIsNone(r["confirmation_source"])
        self.assertEqual(r["boxes"], [])

    def test_three_points_needs_review(self):
        img = _ultrasound_scene()
        for pt in [(180, 160), (320, 160), (180, 280)]:
            _draw_cross(img, *pt, radius=12)
        self._save("three.jpg", img)
        r = reference.auto_evaluate_image(self.d, "_ref_candidates/three.jpg")
        self.assertEqual(r["status"], "needs_review")
        self.assertIn("count_not_multiple_of_4", r["reasons"])

    def test_does_not_write_human_flags(self):
        img = _ultrasound_scene()
        for pt in [(180, 160), (320, 160), (180, 280), (320, 280)]:
            _draw_cross(img, *pt)
        self._save("a.jpg", img)
        reference.auto_evaluate_image(self.d, "_ref_candidates/a.jpg")
        # 人工保存仍独立
        reference.save_review(self.d, "_ref_candidates/a.jpg", selected=True,
                              roi=[60, 50, 580, 450], roi_confirmed=True)
        state = reference.load_review(self.d)["images"]["_ref_candidates/a.jpg"]
        self.assertTrue(state["selected"])
        self.assertTrue(state["roi_confirmed"])
        self.assertFalse(state["boxes_confirmed"])
        self.assertNotEqual(state.get("point_source"), "machine_auto")

    def test_auto_process_patient_counts(self):
        doc = pymupdf.open()
        page = doc.new_page()
        # 两张嵌入图：一张空白纹理、一张带四点
        for seed, with_cross in ((1, False), (2, True)):
            img = _ultrasound_scene()
            if with_cross:
                for pt in [(180, 160), (320, 160), (180, 280), (320, 280)]:
                    _draw_cross(img, *pt, radius=11, gap=2)
            ok, buf = cv2.imencode(".jpg", img)
            page.insert_image(pymupdf.Rect(20, 20 + seed * 100, 120, 100 + seed * 100),
                              stream=buf.tobytes())
        doc.save(self.d / "report.pdf")
        out = reference.auto_process_patient(self.d, extract=True)
        self.assertEqual(out["n_candidates"], 2)
        self.assertEqual(sum(out["counts"].values()), 2)
        self.assertIn(out["counts"]["machine_auto"], (0, 1, 2))
        self.assertTrue((self.d / "_ref_candidates").is_dir())
        # 不写人工确认文件
        self.assertFalse((self.d / reference.REVIEW_FILE).exists())


if __name__ == "__main__":
    unittest.main()
