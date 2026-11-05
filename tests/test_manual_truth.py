"""人工原图标记的保存规则。不读真实影像。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import manual_truth  # noqa: E402


class TestManualTruth(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.image = self.root / "frame.jpg"
        self.image.write_bytes(b"not-a-real-image")

    def tearDown(self):
        self.tmp.cleanup()

    def test_explicit_absence_and_points(self):
        saved = manual_truth.save_mark(self.root, "P009/ref/a.jpg", self.image,
                                        {"no_markers": True, "points": []}, 100, 80)
        self.assertTrue(saved["no_markers"])
        with self.assertRaisesRegex(ValueError, "阴性"):
            manual_truth.validate_mark({"no_markers": False, "points": []}, 100, 80)
        with self.assertRaisesRegex(ValueError, "不能再有点"):
            manual_truth.validate_mark({"no_markers": True, "points": [[1, 1]]}, 100, 80)

    def test_points_must_lie_inside_and_groups_use_each_once(self):
        mark = {"no_markers": False, "points": [[10, 10], [20, 10], [10, 30], [20, 30]],
                "groups": [[0, 1, 2, 3]]}
        checked = manual_truth.validate_mark(mark, 100, 80)
        self.assertEqual(checked["ungrouped"], [])
        with self.assertRaises(ValueError):
            manual_truth.validate_mark({"no_markers": False, "points": [[100, 10]]}, 100, 80)
        with self.assertRaisesRegex(ValueError, "两组"):
            manual_truth.validate_mark({**mark, "groups": [[0, 1, 2, 3], [3, 1, 2, 0]]}, 100, 80)

    def test_match_is_one_to_one_and_respects_tolerance(self):
        paired = manual_truth.match_points([(0, 0), (100, 0)], [(4, 1), (50, 0), (112, 3)], 15)
        self.assertEqual([(m["human_index"], m["detected_index"]) for m in paired["matches"]],
                         [(0, 0), (1, 2)])
        self.assertEqual(paired["extra"], [1])
        self.assertEqual(paired["missed"], [])
        far = manual_truth.match_points([(0, 0)], [(16, 0)], 15)
        self.assertEqual(far["matches"], [])
        self.assertEqual((far["missed"], far["extra"]), ([0], [0]))
        empty = manual_truth.match_points([], [(1, 1)], 15)
        self.assertEqual(empty["extra"], [0])

    def test_save_stays_outside_patient_tree(self):
        manual_truth.save_mark(self.root, "P009/ref/a.jpg", self.image,
                                {"no_markers": False, "points": [[1, 2], [3, 4]], "groups": []}, 50, 40)
        path = manual_truth.truth_path(self.root)
        self.assertTrue(path.is_file())
        self.assertEqual(path.parent.name, "manual_truth")
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(doc["images"]["P009/ref/a.jpg"]["points"], [[1, 2], [3, 4]])
        self.assertTrue(doc["images"]["P009/ref/a.jpg"]["sha256"])


if __name__ == "__main__":
    unittest.main()
