"""底层 caliper 合成回归；不读取患者图，旧三点局部认定不作真值。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from us_copilot_core.caliper import (
    ALGORITHM_VERSION, BRIGHT_THRESH, CLUSTER_GAP, crosses_to_boxes,
    detect_caliper_box, detect_cross_centers,
)


def _blank(width=300, height=240, color=False, value=50):
    shape = (height, width, 3) if color else (height, width)
    return np.full(shape, value, np.uint8)


def _draw_cross(image, cx, cy, radius=8, thickness=2, style="x", value=230, gap=0):
    """合成直线四臂；断开样式直接画四段，不要求中心有亮像素。"""
    directions = ((-1, 0), (1, 0), (0, -1), (0, 1)) if style == "+" else (
        (-1, -1), (1, -1), (-1, 1), (1, 1))
    if image.ndim == 3 and np.isscalar(value):
        value = (int(value),) * 3
    for dx, dy in directions:
        cv2.line(image, (cx + dx * gap, cy + dy * gap),
                 (cx + dx * radius, cy + dy * radius), value, thickness)


class TestDetection(unittest.TestCase):
    def assert_centers(self, actual, expected, tolerance=2):
        self.assertEqual(len(actual), len(expected), actual)
        unmatched = list(actual)
        for x, y in expected:
            choices = [p for p in unmatched if abs(p[0] - x) <= tolerance and abs(p[1] - y) <= tolerance]
            self.assertTrue(choices, f"合成中心 {(x, y)} 未匹配: {actual}")
            unmatched.remove(choices[0])

    def test_complete_white_x_multiscale(self):
        image = _blank(380, 300)
        points = [(35, 60), (115, 60), (235, 60), (70, 180), (210, 200), (320, 200)]
        for point, radius, thickness, value in zip(points, (4, 6, 10, 16, 24, 32),
                                                   (1, 2, 3, 3, 5, 2), (145, 180, 230, 195, 250, 200)):
            _draw_cross(image, *point, radius=radius, thickness=thickness, value=value)
        self.assert_centers(detect_cross_centers(image, [0, 0, 380, 300]), points)

    def test_disconnected_white_x_multiscale(self):
        image = _blank(380, 280)
        points = [(45, 60), (140, 60), (270, 60), (75, 180), (220, 190)]
        for point, radius, thickness, gap in zip(points, (6, 10, 16, 24, 32), (1, 2, 3, 3, 5), (3, 4, 6, 10, 14)):
            _draw_cross(image, *point, radius=radius, thickness=thickness, gap=gap)
            self.assertEqual(int(image[point[1], point[0]]), 50)
        self.assert_centers(detect_cross_centers(image, [0, 0, 380, 280]), points)

    def test_cyan_plus_multiscale_not_bright_gray(self):
        image = _blank(380, 260, color=True)
        points = [(40, 60), (120, 60), (235, 60), (70, 170), (210, 170), (330, 180)]
        for point, radius, thickness, color in zip(points, (4, 6, 10, 16, 24, 32),
                                                   (1, 2, 3, 3, 5, 2),
                                                   ((110, 115, 5), (150, 155, 15), (190, 190, 10),
                                                    (210, 205, 15), (170, 180, 10), (130, 140, 10))):
            _draw_cross(image, *point, radius=radius, thickness=thickness, style="+", value=color)
        self.assertLess(int(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).max()), BRIGHT_THRESH)
        self.assert_centers(detect_cross_centers(image, [0, 0, 380, 260]), points)

    def test_mixed_styles_with_same_color_a(self):
        image = _blank(color=True)
        points = [(65, 80), (215, 80), (70, 175), (210, 175)]
        _draw_cross(image, *points[0], radius=8)
        _draw_cross(image, *points[1], radius=12, style="+", value=(190, 190, 10))
        _draw_cross(image, *points[2], radius=12, gap=5)
        _draw_cross(image, *points[3], radius=16, gap=7)
        cv2.putText(image, "A", (238, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 190, 10), 2)
        self.assert_centers(detect_cross_centers(image, [0, 0, 300, 240]), points)

    def test_cyan_plus_with_bright_core_and_colored_halo(self):
        image = _blank(color=True)
        _draw_cross(image, 150, 120, radius=14, thickness=7, style="+", value=(130, 135, 65))
        _draw_cross(image, 150, 120, radius=10, thickness=2, style="+", value=235)
        cv2.putText(image, "A", (200, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (130, 135, 65), 3)
        self.assert_centers(detect_cross_centers(image, [0, 0, 300, 240]), [(150, 120)])

    def test_thick_broken_x_on_textured_background(self):
        rng = np.random.default_rng(9)
        image = np.clip(rng.normal(105, 38, (100, 100)), 0, 255).astype(np.uint8)
        _draw_cross(image, 50, 50, radius=24, thickness=8, gap=11, value=245)
        self.assert_centers(detect_cross_centers(image, [0, 0, 100, 100]), [(50, 50)])

    def test_tight_roi_no_artificial_matching_margin(self):
        image = _blank()
        _draw_cross(image, 150, 120, radius=16, thickness=2)
        self.assert_centers(detect_cross_centers(image, [130, 100, 170, 140]), [(150, 120)])

    def test_gray_plus_supported(self):
        image = _blank()
        _draw_cross(image, 150, 100, style="+", value=155)
        self.assert_centers(detect_cross_centers(image, [0, 0, 300, 240]), [(150, 100)])

    def test_gray_and_bgr_white_equivalent(self):
        image = _blank()
        _draw_cross(image, 150, 100, radius=12, gap=5)
        roi = [0, 0, 300, 240]
        gray_centers = detect_cross_centers(image, roi)
        self.assert_centers(gray_centers, [(150, 100)])
        self.assertEqual(detect_cross_centers(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), roi), gray_centers)

    def test_broken_four_blocks_legacy_shape(self):
        image = _blank()
        for dx in (-6, 6):
            for dy in (-6, 6):
                image[100 + dy - 2:100 + dy + 3, 150 + dx - 2:150 + dx + 3] = 255
        self.assert_centers(detect_cross_centers(image), [(150, 100)], tolerance=3)

    def test_roi_excludes_top_and_side_letters_before_candidates(self):
        image = _blank(color=True)
        cv2.putText(image, "AAAAAA", (90, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 5), 2)
        cv2.putText(image, "A", (5, 145), cv2.FONT_HERSHEY_SIMPLEX, 1, (180, 180, 5), 2)
        _draw_cross(image, 150, 130, style="+", value=(180, 180, 5))
        _draw_cross(image, 30, 200)
        _draw_cross(image, 260, 50)
        # ROI 外的真实十字也不许进入候选；返回值不能用裁图坐标。
        self.assert_centers(detect_cross_centers(image, [60, 60, 240, 210]), [(150, 130)])

    def test_explicit_roi_no_legacy_margins(self):
        image = _blank(400, 300)
        points = [(18, 18), (380, 20), (18, 280), (380, 280)]
        for point in points:
            _draw_cross(image, *point, radius=6)
        self.assertEqual(detect_cross_centers(image), [])
        self.assert_centers(detect_cross_centers(image, [0, 0, 400, 300]), points)

    def test_roi_coordinate_remap(self):
        image = _blank(500, 360, color=True)
        points = [(295, 170), (410, 270)]
        _draw_cross(image, *points[0], radius=10, style="+", value=(190, 190, 10))
        _draw_cross(image, *points[1], radius=12, gap=5)
        self.assert_centers(detect_cross_centers(image, [240, 120, 480, 320]), points)

    def test_fractional_roi_and_numpy_roi(self):
        image = _blank()
        _draw_cross(image, 150, 130, radius=8)
        self.assert_centers(detect_cross_centers(image, np.array([70.5, 60.5, 240.2, 210.2])), [(150, 130)])

    def test_roi_isolated_from_outside_brightness(self):
        image = _blank(280, 220)
        _draw_cross(image, 140, 110, radius=10, value=140)
        roi = [80, 50, 200, 170]
        clean = detect_cross_centers(image, roi)
        image[:50] = 255
        image[:, :80] = 255
        image[170:] = 255
        image[:, 200:] = 255
        self.assert_centers(clean, [(140, 110)])
        self.assertEqual(detect_cross_centers(image, roi), clean)

    def test_cyan_and_white_a_are_not_crosses(self):
        image = _blank(380, 280, color=True)
        for i, scale in enumerate((0.45, 0.7, 1.0, 1.5, 2.0)):
            for row, color in enumerate(((190, 190, 10), (230, 230, 230))):
                cv2.putText(image, "A", (20 + 65 * i, 70 + 130 * row),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1 + (i % 3))
        self.assertEqual(detect_cross_centers(image, [0, 0, 380, 280]), [])

    def test_continuous_text_not_detected(self):
        image = _blank(400, 240, color=True)
        cv2.putText(image, "MEASUREMENT A123", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 190, 10), 2)
        cv2.putText(image, "AAAA 0123456789", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2)
        self.assertEqual(detect_cross_centers(image, [0, 0, 400, 240]), [])

    def test_line_l_t_dot_and_solid_patch_not_crosses(self):
        image = _blank(color=True)
        color = (190, 190, 10)
        cv2.line(image, (35, 35), (75, 35), color, 2)
        cv2.line(image, (110, 35), (110, 65), color, 2)
        cv2.line(image, (110, 65), (135, 65), color, 2)
        cv2.line(image, (185, 35), (225, 35), color, 2)
        cv2.line(image, (205, 35), (205, 70), color, 2)
        cv2.circle(image, (60, 160), 5, color, -1)
        cv2.rectangle(image, (150, 140), (180, 170), color, -1)
        self.assertEqual(detect_cross_centers(image, [0, 0, 300, 240]), [])

    def test_ruler_band_not_detected(self):
        image = _blank()
        cv2.line(image, (5, 120), (295, 120), 230, 1)
        for x in range(10, 290, 20):
            cv2.line(image, (x, 114), (x, 126), 230, 1)
        self.assertEqual(detect_cross_centers(image, [0, 0, 300, 240]), [])

    def test_blank_no_detection(self):
        for value, color in ((0, False), (50, False), (255, False), (50, True)):
            with self.subTest(value=value, color=color):
                self.assertEqual(detect_cross_centers(_blank(90, 80, color=color, value=value), [0, 0, 90, 80]), [])

    def test_dense_random_noise_no_detection(self):
        for seed in (42, 123):
            with self.subTest(seed=seed):
                image = np.random.default_rng(seed).integers(0, 256, (170, 200), dtype=np.uint8)
                self.assertEqual(detect_cross_centers(image, [0, 0, 200, 170]), [])

    def test_sparse_and_colored_noise_no_detection(self):
        rng = np.random.default_rng(42)
        sparse = _blank(200, 170)
        sparse[rng.random(sparse.shape) < 0.06] = 255
        colored = rng.integers(0, 256, (170, 200, 3), dtype=np.uint8)
        for image in (sparse, colored):
            self.assertEqual(detect_cross_centers(image, [0, 0, 200, 170]), [])

    def test_low_contrast_background_noise_with_cross(self):
        rng = np.random.default_rng(82)
        image = np.clip(rng.normal(70, 8, (200, 240)), 0, 255).astype(np.uint8)
        _draw_cross(image, 120, 100, radius=12, thickness=2, gap=4, value=180)
        self.assert_centers(detect_cross_centers(image, [0, 0, 240, 200]), [(120, 100)])

    def test_invalid_roi(self):
        image = _blank()
        for roi in ([-1, 0, 100, 100], [0, -1, 100, 100], [0, 0, 301, 100],
                    [0, 0, 100, 241], [100, 0, 10, 100], [0, 20, 100, 20],
                    [0, 0, 0, 100], [0, 0, np.nan, 100], [0, 0, np.inf, 100],
                    [0, 0, 100], "abcd", [False, 0, 100, 100], [1.1, 1.1, 1.2, 1.2]):
            with self.subTest(roi=roi), self.assertRaises(ValueError):
                detect_cross_centers(image, roi)

    def test_invalid_images(self):
        for image in (None, np.zeros((0, 10), np.uint8), np.zeros((10,), np.uint8),
                      np.zeros((10, 10, 4), np.uint8), np.full((10, 10), np.nan),
                      np.full((10, 10), -1), np.full((10, 10), 256)):
            with self.subTest(shape=getattr(image, "shape", None)), self.assertRaises(ValueError):
                detect_cross_centers(image)

    def test_tiny_roi_no_detection(self):
        self.assertEqual(detect_cross_centers(_blank(), [10, 10, 16, 16]), [])

    def test_non_contiguous_ndarray(self):
        image = _blank(600, 480)[::2, ::2]
        _draw_cross_copy = image.copy()
        _draw_cross(_draw_cross_copy, 150, 100, radius=10)
        image[:] = _draw_cross_copy
        self.assert_centers(detect_cross_centers(image, [0, 0, 300, 240]), [(150, 100)])


class TestGroups(unittest.TestCase):
    def setUp(self):
        self.first = [(10, 20), (30, 20), (10, 40), (30, 40)]
        self.second = [(100, 120), (130, 120), (100, 150), (130, 150)]

    def test_four_points_default_candidate(self):
        self.assertEqual(crosses_to_boxes(self.first), [(10, 20, 30, 40)])
        self.assertEqual(crosses_to_boxes(np.array(self.first)), [(10, 20, 30, 40)])

    def test_default_rejects_insufficient_or_excess(self):
        for points in ([], self.first[:1], self.first[:2], self.first[:3],
                       self.first + self.second[:1], self.first + self.second):
            with self.subTest(points=points):
                self.assertEqual(crosses_to_boxes(points), [])

    def test_default_rejects_duplicates_bad_points_or_zero_area(self):
        for points in ([self.first[0]] * 4, self.first[:3] + [self.first[0]],
                       [(10, 10), (10, 20), (10, 30), (10, 40)],
                       [(10, 10), (20, 10), (30, 10), (40, 10)],
                       self.first[:3] + [(np.nan, 3)], self.first[:3] + [(np.inf, 3)],
                       self.first[:3] + [("1", 3)], self.first[:3] + [(1,)], None):
            with self.subTest(points=points):
                self.assertEqual(crosses_to_boxes(points), [])

    def test_eight_points_require_explicit_groups(self):
        interleaved = [p for pair in zip(self.first, self.second) for p in pair]
        self.assertEqual(crosses_to_boxes(interleaved), [])
        self.assertEqual(crosses_to_boxes(interleaved, [[0, 2, 4, 6], [1, 3, 5, 7]]),
                         [(10, 20, 30, 40), (100, 120, 130, 150)])

    def test_single_explicit_group(self):
        self.assertEqual(crosses_to_boxes(self.first, [[3, 1, 2, 0]]), [(10, 20, 30, 40)])

    def test_invalid_groups_raise(self):
        points = self.first + self.second
        for groups in ([], [[0, 1, 2]], [[0, 1, 2, 3]], [[0, 1, 2, 3, 4]],
                       [[0, 1, 2, 3], [4, 5, 6, 8]], [[0, 1, 2, 3], [4, 5, 6, -1]],
                       [[0, 1, 2, 3], [4, 5, 6, 6]], [[0, 1, 2, 3], [3, 5, 6, 7]],
                       [[0, 1, 2, 3], [4, 5, 6, True]], [[0, 1, 2, 3], [4, 5, 6, 7.0]],
                       [[0, 1, 2, 3], [4, 5, 6, "7"]], "01234567", (list(range(4)), list(range(4, 8))),
                       [tuple(range(4)), list(range(4, 8))]):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                crosses_to_boxes(points, groups)

    def test_invalid_explicit_centers_or_area_raise(self):
        for points in (self.first[:3] + [self.first[0]], self.first[:3] + [(np.nan, 2)],
                       [(10, 10), (10, 20), (10, 30), (10, 40)], self.first[:3] + [(1,)], None):
            with self.subTest(points=points), self.assertRaises(ValueError):
                crosses_to_boxes(points, [[0, 1, 2, 3]])

    def test_three_groups_use_every_center(self):
        third = [(220, 220), (250, 220), (220, 260), (250, 260)]
        self.assertEqual(crosses_to_boxes(self.first + self.second + third,
                                         [[8, 9, 10, 11], [4, 5, 6, 7], [0, 1, 2, 3]]),
                         [(220, 220, 250, 260), (100, 120, 130, 150), (10, 20, 30, 40)])


class TestFileEntry(unittest.TestCase):
    def test_four_points_candidate_bgr_read_and_metadata(self):
        image = _blank(color=True)
        points = [(65, 65), (220, 65), (65, 175), (220, 175)]
        for i, point in enumerate(points):
            _draw_cross(image, *point, radius=8, style="+" if i == 1 else "x",
                        value=(180, 180, 10) if i == 1 else 230, gap=3 if i == 3 else 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            with patch("us_copilot_core.caliper.cv2.imread", wraps=cv2.imread) as read:
                result = detect_caliper_box(path, roi=[0, 0, 300, 240])
                read.assert_called_once_with(str(path), cv2.IMREAD_COLOR)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["algorithm_version"], ALGORITHM_VERSION)
        self.assertTrue(result["grouping"]["unique"])
        self.assertIn("候选框", result["note"])
        self.assertEqual(len(result["boxes"]), 1)
        np.testing.assert_allclose(result["boxes"][0], [65, 65, 220, 175], atol=2)

    def test_eight_points_entry_with_and_without_groups(self):
        image = _blank(360, 240, color=True)
        points = [(45, 60), (45, 170), (130, 60), (130, 170),
                  (220, 60), (220, 170), (310, 60), (310, 170)]
        for point in points:
            _draw_cross(image, *point, radius=6, style="+", value=(170, 180, 10))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            roi = [0, 0, 360, 240]
            default = detect_caliper_box(path, roi)
            # 显式 groups 必须用检测返回的索引，不能假设与绘制顺序一致
            grouped = detect_caliper_box(path, roi, default["groups"])
            with self.assertRaises(ValueError):
                detect_caliper_box(path, roi, [[0, 1, 2, 3]])
        self.assertEqual(default["n"], 8)
        # 两组矩形分离明确时，suggest_groups 应给出唯一分组（不是 Top4 凑点）
        self.assertEqual(default["status"], "candidate")
        self.assertTrue(default["grouping"]["unique"])
        self.assertEqual(len(default["boxes"]), 2)
        self.assertEqual(grouped["status"], "candidate")
        self.assertEqual(len(grouped["boxes"]), 2)
        np.testing.assert_allclose(sorted(default["boxes"]),
                                   [[45, 60, 130, 170], [220, 60, 310, 170]], atol=2)

    def test_faint_fourth_is_found_near_parallelogram_not_invented(self):
        """全图检测只给出三点时，在平行四边形顶点附近找回第四个真实标记，而不是写下几何点。"""
        from us_copilot_core.caliper import complete_fourth_point
        image = _blank(420, 320, color=True, value=70)
        found = [(110, 90), (110, 200), (250, 90)]
        for point in found:
            _draw_cross(image, *point, radius=8, value=240)
        fourth = (258, 188)  # 偏离精确顶点 (250, 200)
        _draw_cross(image, *fourth, radius=8, style="+", value=230)
        dets = [{"x": x, "y": y, "radius": 8, "style": "x", "color": "white", "score": 1.0}
                for x, y in found]
        rec = complete_fourth_point(image, dets, [0, 0, 420, 320])
        self.assertIsNotNone(rec)
        self.assertTrue(rec["recovered"])
        self.assertLess(abs(rec["x"] - fourth[0]) + abs(rec["y"] - fourth[1]), 8)
        self.assertNotEqual((rec["x"], rec["y"]), (250, 200))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            with patch("us_copilot_core.caliper.detect_cross_detections", return_value=dets):
                result = detect_caliper_box(path, [0, 0, 420, 320])
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["status"], "candidate")
        self.assertIn("平行四边形", result["note"])

    def test_three_points_without_a_nearby_mark_are_not_completed(self):
        image = _blank(420, 320, color=True, value=70)
        for point in [(110, 90), (110, 200), (250, 90)]:
            _draw_cross(image, *point, radius=8, value=240)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            result = detect_caliper_box(path, [0, 0, 420, 320])
        self.assertEqual(result["n"], 3)
        self.assertIsNone(result["recovered"])
        self.assertEqual(result["status"], "needs_review")

    def test_insufficient_entry_needs_review(self):
        image = _blank()
        for point in [(70, 80), (210, 80), (70, 180)]:
            _draw_cross(image, *point)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            result = detect_caliper_box(path, [0, 0, 300, 240])
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["boxes"], [])
        self.assertEqual(result["status"], "needs_review")

    def test_blank_entry_not_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.png"
            self.assertTrue(cv2.imwrite(str(path), _blank(80, 60)))
            result = detect_caliper_box(path, [0, 0, 80, 60])
        self.assertEqual(result["centers"], [])
        self.assertEqual(result["boxes"], [])
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["status"], "not_selected")
        self.assertIn("暂不入选", result["note"])
        self.assertIn("不是确定无医生提示", result["note"])

    def test_unreadable_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.png"
            path.write_bytes(b"not an image")
            with self.assertRaises(FileNotFoundError):
                detect_caliper_box(path)

    def test_legacy_constants_importable(self):
        self.assertEqual(BRIGHT_THRESH, 200)
        self.assertEqual(CLUSTER_GAP, 12)


if __name__ == "__main__":
    unittest.main()
