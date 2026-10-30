"""规则质控 qc.py。合成数据；每条规则都有"该报"和"不该报"两个方向。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import qc  # noqa: E402

W, H = 400, 300


def rect(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def doc(shapes, w=W, h=H, image="a.jpg"):
    return {"version": "5.0", "flags": {}, "imagePath": image, "imageData": None,
            "imageHeight": h, "imageWidth": w,
            "shapes": [{"label": l, "points": p, "shape_type": "polygon", "flags": {}}
                       for l, p in shapes]}


def codes(issues, level=None):
    return sorted({i["code"] for i in issues if level is None or i["level"] == level})


class TestCheckDoc(unittest.TestCase):
    def test_clean_doc_has_no_issues(self):
        self.assertEqual(qc.check_doc(doc([("mass", rect(100, 100, 200, 180))]), "a.json", 0.0), [])

    def test_label_outside_vocabulary_is_error(self):
        i = qc.check_doc(doc([("lesion", rect(100, 100, 200, 180))]), "a.json")
        self.assertEqual(codes(i, "error"), ["bad_label"])

    def test_out_of_bounds_is_error_and_skips_geometry(self):
        i = qc.check_doc(doc([("mass", rect(100, 100, W, 180))]), "a.json")   # x=W 越界
        self.assertEqual(codes(i, "error"), ["invalid"])
        self.assertEqual(codes(i, "warning"), [])      # 结构坏了不再算几何

    def test_non_dict_is_error_not_crash(self):
        self.assertEqual(codes(qc.check_doc([], "a.json")), ["invalid"])

    def test_empty_shapes_is_a_warning_not_an_error(self):
        i = qc.check_doc(doc([]), "a.json")
        self.assertEqual((codes(i, "error"), codes(i, "warning")), ([], ["no_shapes"]))

    def test_tiny_and_huge(self):
        self.assertEqual(codes(qc.check_doc(doc([("mass", rect(10, 10, 15, 15))]), "a")), ["tiny_shape"])
        self.assertEqual(codes(qc.check_doc(doc([("mass", rect(5, 5, 390, 290))]), "a")), ["huge_shape"])

    def test_overlap_vs_duplicate_vs_touching_but_separate(self):
        a = rect(100, 100, 200, 180)
        # 相连但已切开（共边，不重叠）→ 合规，不该报
        self.assertEqual(qc.check_doc(doc([("mass", a), ("mass", rect(201, 100, 300, 180))]), "a"), [])
        # 重叠约 30% → overlapping_shapes
        self.assertEqual(codes(qc.check_doc(doc([("mass", a), ("mass", rect(170, 100, 270, 180))]), "a")),
                         ["overlapping_shapes"])
        # 几乎重合 → duplicate_shape（且不重复报 overlapping）
        self.assertEqual(codes(qc.check_doc(doc([("mass", a), ("cystic", rect(101, 101, 200, 180))]), "a")),
                         ["duplicate_shape"])

    def test_line_shape_is_noted_not_crashing(self):
        d = doc([("mass", rect(100, 100, 200, 180))])
        d["shapes"].append({"label": "mass", "points": [[1, 1], [50, 50], [90, 20]],
                            "shape_type": "linestrip", "flags": {}})
        self.assertIn("non_area_shape", codes(qc.check_doc(d, "a")))

    def test_color_flag_only_on_annotated_frames_and_above_threshold(self):
        d = doc([("mass", rect(100, 100, 200, 180))])
        self.assertIn("color_frame_annotated", codes(qc.check_doc(d, "a", qc.COLOR_FRAC_FLAG + 0.01)))
        self.assertNotIn("color_frame_annotated", codes(qc.check_doc(d, "a", qc.COLOR_FRAC_FLAG)))   # 边界不含
        self.assertNotIn("color_frame_annotated", codes(qc.check_doc(d, "a", None)))


class TestColorFraction(unittest.TestCase):
    def test_gray_is_zero_and_color_blob_is_measured(self):
        gray = np.full((H, W, 3), 90, np.uint8)
        self.assertEqual(qc.color_fraction(gray), 0.0)
        self.assertEqual(qc.color_fraction(gray[..., 0]), 0.0)
        img = gray.copy()
        img[100:160, 150:250] = (0, 0, 255)          # 红色血流块 6000px
        f = qc.color_fraction(img)
        center = (H * 0.8) * (W * 0.8)
        self.assertAlmostEqual(f, 6000 / center, places=3)

    def test_color_in_the_border_is_ignored(self):
        img = np.full((H, W, 3), 90, np.uint8)
        img[:, :20] = (0, 0, 255)                    # 左边缘的界面彩色图标
        self.assertEqual(qc.color_fraction(img), 0.0)

    def test_jpeg_noise_in_gray_image_is_not_color(self):
        rng = np.random.default_rng(0)
        g = cv2.GaussianBlur(rng.integers(0, 255, (H, W)).astype(np.uint8), (0, 0), 2)
        ok, buf = cv2.imencode(".jpg", cv2.merge([g, g, g]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        self.assertLess(qc.color_fraction(cv2.imdecode(buf, cv2.IMREAD_COLOR)), 0.001)


class TestQcPatient(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name) / "P9"
        self.d.mkdir()

    def tearDown(self):
        self._t.cleanup()

    def _img(self, name, color=False):
        img = np.full((H, W, 3), 90, np.uint8)
        if color:
            img[80:200, 100:300] = (0, 0, 255)
        assert cv2.imwrite(str(self.d / name), img)

    def _json(self, name, shapes, where=None):
        p = (where or self.d) / name
        p.write_text(json.dumps(doc(shapes, image=Path(name).with_suffix(".jpg").name)), encoding="utf-8")

    def test_report_and_color_candidates(self):
        self._img("a.jpg")
        self._img("b.jpg", color=True)
        self._img("c.jpg", color=True)
        self._json("a.json", [("mass", rect(100, 100, 200, 180))])
        self._json("b.json", [("mass", rect(100, 100, 200, 180))])          # 标在彩色帧上
        r = qc.qc_patient(self.d)
        self.assertEqual((r["n_json"], r["n_images"], r["n_errors"]), (2, 3, 0))
        self.assertTrue(r["ok"])
        self.assertEqual(r["by_code"], {"color_frame_annotated": 1})
        cand = {c["image"]: c["annotated"] for c in r["color_candidates"]}
        self.assertEqual(cand, {"b.jpg": True, "c.jpg": False})            # c 没标，只当候选提示

    def test_ai_baseline_and_prediction_dirs_are_not_checked(self):
        self._img("a.jpg")
        self._json("a.json", [("mass", rect(100, 100, 200, 180))])
        for sub in ("_ai_original", "_predictions"):
            (self.d / sub).mkdir()
            self._json("a.json", [("lesion", rect(100, 100, 200, 180))], where=self.d / sub)
        (self.d / "_corrections.jsonl").write_text("{}", encoding="utf-8")
        (self.d / "_recycled.json").write_text("{}", encoding="utf-8")
        r = qc.qc_patient(self.d)
        self.assertEqual((r["n_json"], r["n_errors"]), (1, 0))

    def test_ref_dir_is_checked(self):
        (self.d / "ref").mkdir()
        self._img("a.jpg")
        self._json("ref_01.json", [("lesion", rect(100, 100, 200, 180))], where=self.d / "ref")
        self.assertEqual(qc.qc_patient(self.d)["by_code"], {"bad_label": 1})

    def test_corrupt_json_is_an_error_not_a_crash(self):
        self._img("a.jpg")
        (self.d / "a.json").write_text("{not json", encoding="utf-8")
        r = qc.qc_patient(self.d)
        self.assertEqual(r["by_code"], {"invalid": 1})
        self.assertFalse(r["ok"])

    def test_issue_cap_keeps_full_counts_and_puts_errors_first(self):
        for k in range(8):
            self._img(f"f{k}.jpg")
            self._json(f"f{k}.json", [("mass", rect(10, 10, 14, 14))] if k < 5      # tiny 警告
                       else [("lesion", rect(100, 100, 200, 180))])                 # bad_label 错误
        r = qc.qc_patient(self.d, max_issues=4)
        self.assertEqual((r["n_errors"], r["n_warnings"]), (3, 5))
        self.assertEqual(len(r["issues"]), 4)
        self.assertTrue(r["truncated"])
        self.assertEqual([i["level"] for i in r["issues"][:3]], ["error"] * 3)

    def test_read_only(self):
        self._img("a.jpg")
        self._json("a.json", [("lesion", rect(100, 100, 200, 180))])
        before = {p: p.read_bytes() for p in self.d.rglob("*") if p.is_file()}
        qc.qc_patient(self.d)
        self.assertEqual({p: p.read_bytes() for p in self.d.rglob("*") if p.is_file()}, before)
        self.assertEqual(set(self.d.rglob("*")), set(before) | {p for p in self.d.rglob("*") if p.is_dir()})


if __name__ == "__main__":
    unittest.main()
