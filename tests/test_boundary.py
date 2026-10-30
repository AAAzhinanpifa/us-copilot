"""带符号边界位移（boundary.py）+ 账本 v2 + 飞轮偏差统计的回归测试。

数值用例都有闭式解（圆/矩形的均匀外扩），测的是定义本身，不是"能跑通"。
用法：python -m unittest discover -s tests -v
"""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_p0 import make_patient  # noqa: E402
from us_copilot_core import annotate, boundary, flywheel, labelme_io, recycle  # noqa: E402

BIG_W, BIG_H = 400, 300   # 只给纯函数测试用，不需要真实图像


def circle(cx, cy, r, n=180):
    return [[cx + r * math.cos(t), cy + r * math.sin(t)]
            for t in (2 * math.pi * k / n for k in range(n))]


def rect(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def doc(*shapes, w=BIG_W, h=BIG_H):
    """shapes: (label, poly) 或 (label, poly, shape_type, points)。"""
    out = []
    for s in shapes:
        label, poly = s[0], s[1]
        out.append({"label": label, "points": poly, "shape_type": "polygon",
                    "group_id": None, "flags": {}})
    return {"version": "5.0.1", "flags": {}, "shapes": out, "imagePath": "a.jpg",
            "imageData": None, "imageHeight": h, "imageWidth": w}


def one(before, after):
    r = boundary.compare_docs(before, after)
    return r, r["lesions"][0]


class TestDisplacementDefinition(unittest.TestCase):
    def test_identical_is_zero(self):
        d = doc(("mass", circle(150, 120, 40)))
        r, les = one(d, d)
        self.assertEqual(les["status"], "matched")
        self.assertAlmostEqual(les["displacement_px"], 0.0, places=6)
        self.assertEqual(r["n_matched"], 1)

    def test_uniform_expansion_of_circle_equals_offset(self):
        for d_px in (1, 3, 5, 10):
            with self.subTest(d=d_px):
                _, les = one(doc(("mass", circle(150, 120, 40))),
                             doc(("mass", circle(150, 120, 40 + d_px))))
                self.assertAlmostEqual(les["displacement_px"], d_px, delta=0.05)
                self.assertAlmostEqual(les["displacement_rel"], d_px / 40, delta=0.002)

    def test_uniform_shrink_is_negative_and_symmetric(self):
        _, les = one(doc(("mass", circle(150, 120, 40))), doc(("mass", circle(150, 120, 35))))
        self.assertAlmostEqual(les["displacement_px"], -5, delta=0.05)

    def test_rectangle_each_side_moved_three_px(self):
        # ΔA = 46*36-40*30 = 456，两周长均值 (140+164)/2 = 152 → 恰为 3.0
        _, les = one(doc(("mass", rect(100, 100, 140, 130))),
                     doc(("mass", rect(97, 97, 143, 133))))
        self.assertAlmostEqual(les["displacement_px"], 3.0, places=6)

    def test_pure_translation_is_not_an_expansion(self):
        r, les = one(doc(("mass", circle(150, 120, 40))), doc(("mass", circle(158, 120, 40))))
        self.assertAlmostEqual(les["displacement_px"], 0.0, places=3)
        self.assertLess(les["iou"], 0.95)       # 但确实改了，iou 能看出

    def test_rel_is_scale_free(self):
        _, small = one(doc(("mass", circle(100, 100, 10))), doc(("mass", circle(100, 100, 12))))
        _, large = one(doc(("mass", circle(200, 150, 100))), doc(("mass", circle(200, 150, 120))))
        self.assertAlmostEqual(small["displacement_rel"], large["displacement_rel"], delta=0.005)
        self.assertGreater(large["displacement_px"], small["displacement_px"] * 5)

    def test_degenerate_ai_polygon_gives_none(self):
        d, rel, a_ai, _ = boundary.displacement([[1, 1], [5, 5], [9, 9]], rect(10, 10, 40, 40))
        self.assertIsNone(d)
        self.assertIsNone(rel)
        self.assertEqual(a_ai, 0.0)


class TestMultiLesionMatching(unittest.TestCase):
    A = ("mass", circle(100, 100, 30))
    B = ("cystic", circle(300, 200, 20))

    def test_opposite_directions_do_not_cancel(self):
        before = doc(self.A, self.B)
        after = doc(("mass", circle(100, 100, 34)), ("cystic", circle(300, 200, 16)))
        r = boundary.compare_docs(before, after)
        by = {x["label_after"]: x["displacement_px"] for x in r["lesions"]}
        self.assertAlmostEqual(by["mass"], 4, delta=0.05)
        self.assertAlmostEqual(by["cystic"], -4, delta=0.05)
        self.assertAlmostEqual(r["displacement_px"], 0.0, delta=0.05)   # 平均抵消，逐病灶不抵消

    def test_shape_order_does_not_matter(self):
        before = doc(self.A, self.B)
        after = doc(("mass", circle(100, 100, 34)), ("cystic", circle(300, 200, 16)))
        swapped = doc(("cystic", circle(300, 200, 16)), ("mass", circle(100, 100, 34)))
        a = {x["label_after"]: x["displacement_px"] for x in boundary.compare_docs(before, after)["lesions"]}
        b = {x["label_after"]: x["displacement_px"] for x in boundary.compare_docs(before, swapped)["lesions"]}
        self.assertEqual(a, b)

    def test_added_and_deleted(self):
        r = boundary.compare_docs(doc(self.A, self.B), doc(self.A, ("mixed", circle(60, 250, 15))))
        st = sorted(x["status"] for x in r["lesions"])
        self.assertEqual(st, ["added", "deleted", "matched"])
        self.assertEqual((r["n_matched"], r["n_added"], r["n_deleted"]), (1, 1, 1))

    def test_below_min_iou_is_delete_plus_add_not_a_correction(self):
        r = boundary.compare_docs(doc(("mass", circle(100, 100, 30))),
                                  doc(("mass", circle(150, 100, 30))))     # 几乎不重叠
        self.assertEqual((r["n_matched"], r["n_added"], r["n_deleted"]), (0, 1, 1))
        self.assertIsNone(r["displacement_px"])

    def test_label_change_is_kept(self):
        _, les = one(doc(self.A), doc(("mixed", circle(100, 100, 30))))
        self.assertEqual((les["label_before"], les["label_after"]), ("mass", "mixed"))

    def test_empty_after_means_everything_deleted(self):
        r = boundary.compare_docs(doc(self.A), doc())
        self.assertEqual((r["n_matched"], r["n_deleted"]), (0, 1))


class TestShapeTypes(unittest.TestCase):
    def test_rectangle_two_points_is_a_filled_area(self):
        poly = labelme_io.shape_polygon({"shape_type": "rectangle", "points": [[40, 30], [10, 10]]})
        self.assertEqual(sorted(map(tuple, poly)), [(10, 10), (10, 30), (40, 10), (40, 30)])

    def test_circle_becomes_polygon(self):
        poly = labelme_io.shape_polygon({"shape_type": "circle", "points": [[50, 50], [60, 50]]})
        self.assertEqual(len(poly), 64)
        self.assertAlmostEqual(boundary._area_perimeter(poly)[0], math.pi * 100, delta=3)

    def test_non_area_shapes_are_skipped_and_counted(self):
        d = doc(("mass", circle(100, 100, 30)))
        d["shapes"].append({"label": "x", "points": [[1, 1], [9, 9]], "shape_type": "linestrip"})
        r = boundary.compare_docs(d, d)
        self.assertEqual(r["n_skipped_shapes"], 2)       # 前后各一份
        self.assertEqual(r["n_matched"], 1)

    def test_poly_mask_fills_rectangles(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "a.json"
            d = doc(("mass", rect(0, 0, 1, 1)), w=100, h=100)
            d["shapes"][0].update(shape_type="rectangle", points=[[10, 10], [30, 20]])
            p.write_text(json.dumps(d))
            self.assertGreater(int(labelme_io.poly_mask(p).sum()), 150)   # 以前是一条线


class TestLedgerV2(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.p = make_patient(self.root, "P900")
        self._env = mock.patch.dict(os.environ, {"US_BACKEND": "stub"})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    @staticmethod
    def _scale(path: Path, factor: float):
        d = json.loads(path.read_text())
        for s in d["shapes"]:
            xs = [x for x, _ in s["points"]]
            ys = [y for _, y in s["points"]]
            cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
            s["points"] = [[cx + (x - cx) * factor, cy + (y - cy) * factor] for x, y in s["points"]]
        path.write_text(json.dumps(d))

    def _records(self):
        return [json.loads(l) for l in (self.p / "_corrections.jsonl").read_text().splitlines()]

    def test_recycle_writes_signed_displacement(self):
        r = annotate.preannotate(self.p, [{"label": "mass", "box": [10, 10, 90, 80]}])
        self._scale(Path(r["json_path"]), 1.15)                   # 人向外扩
        res = recycle.recycle(self.p)
        rec = res["records"][0]
        self.assertEqual(rec["v"], 2)
        self.assertGreater(rec["displacement_px"], 0)
        self.assertEqual(rec["n_matched"], 1)
        self.assertEqual(rec["lesions"][0]["label_after"], "mass")
        for k in ("px_changed", "iou", "area_ratio", "seconds", "ts"):
            self.assertIn(k, rec)                                 # 旧字段全部保留

    def test_shrink_is_negative(self):
        r = annotate.preannotate(self.p, [{"label": "mass", "box": [10, 10, 90, 80]}])
        self._scale(Path(r["json_path"]), 0.8)
        self.assertLess(recycle.recycle(self.p)["records"][0]["displacement_px"], 0)

    def test_two_lesions_get_independent_signs(self):
        r = annotate.preannotate(self.p, [{"label": "mass", "box": [10, 10, 80, 80]},
                                          {"label": "cystic", "box": [100, 20, 180, 90]}])
        path = Path(r["json_path"])
        d = json.loads(path.read_text())
        for s, f in zip(d["shapes"], (1.2, 0.8)):
            xs = [x for x, _ in s["points"]]
            ys = [y for _, y in s["points"]]
            cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
            s["points"] = [[cx + (x - cx) * f, cy + (y - cy) * f] for x, y in s["points"]]
        path.write_text(json.dumps(d))
        rec = recycle.recycle(self.p)["records"][0]
        by = {x["label_after"]: x["displacement_px"] for x in rec["lesions"]}
        self.assertGreater(by["mass"], 0)
        self.assertLess(by["cystic"], 0)

    def test_idempotent_still_holds(self):
        r = annotate.preannotate(self.p, [{"label": "mass", "box": [10, 10, 90, 80]}])
        self._scale(Path(r["json_path"]), 1.1)
        recycle.recycle(self.p)
        self.assertEqual(recycle.recycle(self.p)["n"], 0)
        self.assertEqual(len(self._records()), 1)

    def test_flywheel_reports_bias_by_label(self):
        r = annotate.preannotate(self.p, [{"label": "mass", "box": [10, 10, 90, 80]}])
        self._scale(Path(r["json_path"]), 1.15)
        recycle.recycle(self.p)
        c = flywheel.build_curves(self.root)
        mass = c["boundary_bias"]["by_label"]["mass"]
        self.assertEqual((mass["n"], mass["frac_expanded"], mass["enough"]), (1, 1.0, False))
        self.assertGreater(mass["mean_px"], 0)


class TestBoundaryBiasStats(unittest.TestCase):
    @staticmethod
    def rec(label, px, rel=None, v=2, status="matched"):
        return {"v": v, "lesions": [{"status": status, "label_after": label,
                                     "displacement_px": px, "displacement_rel": rel}]}

    def test_summary_numbers(self):
        recs = [self.rec("mass", x, x / 40) for x in (2, 4, 6, -1)] + [self.rec("cystic", -3, -0.2)]
        b = flywheel.boundary_bias(recs)["by_label"]
        self.assertEqual(b["mass"]["n"], 4)
        self.assertAlmostEqual(b["mass"]["mean_px"], 2.75)
        self.assertAlmostEqual(b["mass"]["median_px"], 3.0)
        self.assertAlmostEqual(b["mass"]["frac_expanded"], 0.75)
        self.assertEqual(b["cystic"]["frac_expanded"], 0.0)
        self.assertIsNone(b["cystic"]["std_px"])           # 单个样本没有标准差

    def test_enough_flag_threshold(self):
        n = flywheel.MIN_LESIONS_FOR_BIAS
        self.assertFalse(flywheel.boundary_bias([self.rec("mass", 1.0)] * (n - 1))["by_label"]["mass"]["enough"])
        self.assertTrue(flywheel.boundary_bias([self.rec("mass", 1.0)] * n)["by_label"]["mass"]["enough"])

    def test_old_records_and_unmatched_are_excluded_but_counted(self):
        recs = [self.rec("mass", 3.0), {"px_changed": 5}, self.rec("mass", None, status="added"),
                self.rec("mass", 5.0, v=1)]
        out = flywheel.boundary_bias(recs)
        self.assertEqual(out["by_label"]["mass"]["n"], 1)
        self.assertEqual((out["n_records_with_displacement"], out["n_records_without_displacement"]), (2, 2))

    def test_no_data_is_empty_not_error(self):
        self.assertEqual(flywheel.boundary_bias([])["by_label"], {})


if __name__ == "__main__":
    unittest.main()
