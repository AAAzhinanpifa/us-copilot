"""路线 B 排序辅助的编排层（annotate.suggest_frames）与区分度判断。全部合成数据。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import annotate, reference, retrieval  # noqa: E402

W, H = 320, 240
BOX = [100, 80, 160, 130]


def _bg(seed: int) -> np.ndarray:
    """平滑纹理背景，亮度压在 20~170，保证不会被 caliper 当成亮十字。"""
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.integers(0, 255, (H, W)).astype(np.uint8), (0, 0), 3)
    g = cv2.normalize(g, None, 20, 170, cv2.NORM_MINMAX)
    return g


def _write(path: Path, gray: np.ndarray) -> None:
    assert cv2.imwrite(str(path), gray, [cv2.IMWRITE_JPEG_QUALITY, 98])


def make_patient(root: Path, pid="P9", with_ref=True) -> tuple[Path, np.ndarray]:
    d = root / pid
    d.mkdir()
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), "x")
    doc.save(d / "report.pdf")
    ref = _bg(1)
    # 在参照帧的框内放一个有结构的"病灶"：明暗块
    cv2.ellipse(ref, (130, 105), (26, 20), 0, 0, 360, 60, -1)
    cv2.circle(ref, (125, 100), 8, 140, -1)
    if with_ref:
        (d / "ref").mkdir()
        _write(d / "ref" / "ref_01.jpg", ref)
    return d, ref


def add_frames(d: Path, ref: np.ndarray, n_miss=6, hit=True, same=True) -> None:
    patch = ref[BOX[1] - 10:BOX[3] + 10, BOX[0] - 10:BOX[2] + 10]
    if same:
        _write(d / "20250101120000001.jpg", ref)               # 参照帧原件（文件夹里也有一份）
    if hit:
        f = _bg(50)
        f[130:130 + patch.shape[0], 180:180 + patch.shape[1]] = patch   # 同一病灶换了位置
        _write(d / "20250101120100001.jpg", f)
    for k in range(n_miss):
        _write(d / f"2025010112{10 + k:02d}00001.jpg", _bg(100 + k))


class TestSuggestFrames(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.root = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def test_same_image_is_excluded_without_being_told_its_name(self):
        d, ref = make_patient(self.root)
        add_frames(d, ref)
        r = annotate.suggest_frames(d, box=BOX)
        self.assertEqual(r["n_same_as_ref"], 1)
        self.assertNotIn("20250101120000001.jpg", [f["name"] for f in r["top_frames"]])
        self.assertTrue(all(f["score"] < retrieval.SAME_IMAGE_SCORE for f in r["top_frames"]))

    def test_same_image_does_not_inflate_minute_scores(self):
        """P006 的教训：原件 0.99 若不剔除，会让它所在的分钟段虚高到第一。"""
        d, ref = make_patient(self.root)
        add_frames(d, ref, hit=False)
        r = annotate.suggest_frames(d, box=BOX)
        self.assertLess(r["minutes"][0]["best"], retrieval.SAME_IMAGE_SCORE)
        self.assertFalse(r["distinct"], "只有原件、没有真命中时，不应显示'有区分度'")

    def test_true_hit_ranks_first_and_is_distinct(self):
        d, ref = make_patient(self.root)
        add_frames(d, ref)
        r = annotate.suggest_frames(d, box=BOX)
        self.assertEqual(r["top_frames"][0]["name"], "20250101120100001.jpg")
        self.assertTrue(r["distinct"])
        self.assertEqual(r["box_source"], "given")

    def test_flat_scores_are_reported_as_not_distinct(self):
        d, ref = make_patient(self.root)
        add_frames(d, ref, hit=False)
        r = annotate.suggest_frames(d, box=BOX)
        self.assertFalse(r["distinct"])
        self.assertLess(r["gap"], retrieval.DISTINCT_GAP)

    def test_reports_do_not_write_anything(self):
        d, ref = make_patient(self.root)
        add_frames(d, ref)
        before = sorted(p.relative_to(d).as_posix() for p in d.rglob("*"))
        annotate.suggest_frames(d, box=BOX)
        self.assertEqual(sorted(p.relative_to(d).as_posix() for p in d.rglob("*")), before)

    # ---- 框的来源与失败路径 ----
    def test_no_reference_image_stops(self):
        d, ref = make_patient(self.root, with_ref=False)
        add_frames(d, ref)
        with self.assertRaises(annotate.NoReferenceError):
            annotate.suggest_frames(d, box=BOX)

    def test_unreviewed_reference_stops_without_detecting(self):
        d, ref = make_patient(self.root)
        add_frames(d, ref)
        with mock.patch("us_copilot_core.caliper.detect_caliper_box") as detector:
            with self.assertRaisesRegex(ValueError, "ref-review"):
                annotate.suggest_frames(d)
            detector.assert_not_called()

    def test_roi_only_without_confirmed_groups_stops(self):
        d, ref = make_patient(self.root)
        add_frames(d, ref)
        reference.save_review(d, "ref/ref_01.jpg", selected=True,
                              roi=[0, 0, W, H], roi_confirmed=True)
        with self.assertRaisesRegex(ValueError, "每组四点"):
            annotate.suggest_frames(d)

    def test_confirmed_four_point_box_is_used_without_redetection(self):
        d, ref = make_patient(self.root)
        add_frames(d, ref)
        reference.save_review(d, "ref/ref_01.jpg", selected=True, roi=[0, 0, W, H],
                              roi_confirmed=True, centers=[[100, 80], [160, 130], [130, 80], [130, 130]],
                              groups=[[0, 1, 2, 3]], rejected=[], expected_groups=1, boxes_confirmed=True)
        with mock.patch("us_copilot_core.caliper.detect_caliper_box") as detector:
            r = annotate.suggest_frames(d)
            detector.assert_not_called()
        self.assertEqual((r["box_source"], r["n_crosses"]), ("caliper", 4))
        self.assertEqual(r["box"], [float(v) for v in BOX])
        self.assertEqual(r["group_id"], "G1")

    def test_multigroup_reference_requires_explicit_group(self):
        d, ref = make_patient(self.root)
        add_frames(d, ref)
        pts = [[100, 80], [160, 130], [130, 80], [130, 130],
               [180, 100], [220, 100], [180, 140], [220, 140]]
        reference.save_review(d, "ref/ref_01.jpg", selected=True, roi=[0, 0, W, H],
                              roi_confirmed=True, centers=pts, groups=[[0,1,2,3], [4,5,6,7]],
                              rejected=[], expected_groups=2, boxes_confirmed=True)
        with self.assertRaisesRegex(ValueError, "group_id"):
            annotate.suggest_frames(d)
        self.assertEqual(annotate.suggest_frames(d, group_id="G2")["box"], [180.,100.,220.,140.])

    def test_bad_given_boxes_are_rejected(self):
        d, ref = make_patient(self.root)
        add_frames(d, ref)
        for bad in ([0, 0, 0, 10], [10, 10, 5, 5], [-1, 0, 50, 50], [0, 0, W + 1, 50], [1, 2, 3]):
            with self.subTest(box=bad), self.assertRaises(ValueError):
                annotate.suggest_frames(d, box=bad)

    def test_ref_image_outside_patient_is_rejected(self):
        d, ref = make_patient(self.root)
        add_frames(d, ref)
        other = self.root / "elsewhere.jpg"
        _write(other, ref)
        with self.assertRaises(ValueError):
            annotate.suggest_frames(d, ref_image=other, box=BOX)


class TestRankReportFields(unittest.TestCase):
    def test_gap_and_distinct_are_consistent(self):
        rows = [{"name": f"{i}.jpg", "score": s, "minute": "", "is_ref": False}
                for i, s in enumerate([0.9, 0.5, 0.5, 0.5, 0.5])]
        rep = retrieval.rank_report(rows)
        self.assertAlmostEqual(rep["gap"], 0.4, places=3)
        self.assertTrue(rep["distinct"])
        flat = [{**r, "score": 0.6 - 0.01 * i} for i, r in enumerate(rows)]
        self.assertFalse(retrieval.rank_report(flat)["distinct"])

    def test_empty_input_is_not_distinct(self):
        rep = retrieval.rank_report([])
        self.assertFalse(rep["distinct"])
        self.assertEqual(rep["gap"], 0.0)


if __name__ == "__main__":
    unittest.main()
