"""模块 1：多病灶预标注回归测试。合成患者 + stub 后端，全部在临时目录里跑，不碰 data/。

用法：python -m unittest discover -s tests -v
真模型冒烟（需要权重，慢）：US_TEST_MEDSAM2=1 python -m unittest tests.test_multilesion.TestRealMedSAM2
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_p0 import H, W, make_patient, selfcheck  # noqa: E402
from us_copilot_core import annotate, cli, infer, labelme_io, recycle  # noqa: E402

THREE = [
    {"label": "mass", "box": [10, 10, 70, 60]},
    {"label": "cystic", "box": [90, 15, 130, 45]},
    {"label": "mixed", "box": [140, 20, 190, 80]},
]
# 两个互相重叠的框：模拟浸润连成一片的相连病灶
CONNECTED = [
    {"label": "mass", "box": [10, 10, 90, 80]},
    {"label": "mixed", "box": [60, 20, 150, 80]},
]


def _doc(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.p = make_patient(self.root, "P900")
        self._env = mock.patch.dict(os.environ, {"US_BACKEND": "stub", "US_ROOT": str(self.root)})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()


class TestMultiLesion(_Case):
    def test_three_lesions_three_polygons(self):
        r = annotate.preannotate(self.p, THREE)
        self.assertEqual((r["status"], r["n_shapes"], r["empty_lesions"]), ("saved", 3, []))
        doc = _doc(r["json_path"])
        self.assertEqual([s["label"] for s in doc["shapes"]], ["mass", "cystic", "mixed"])
        self.assertEqual(selfcheck.check_doc(doc), [])
        self.assertEqual(labelme_io.validate_labelme(doc), [])
        self.assertEqual(_doc(self.p / "ref" / "_ai_original" / "ref_01.json"), doc)

    def test_each_polygon_stays_inside_its_own_box(self):
        doc = _doc(annotate.preannotate(self.p, THREE)["json_path"])
        for s, les in zip(doc["shapes"], THREE):
            x1, y1, x2, y2 = les["box"]
            for x, y in s["points"]:
                self.assertTrue(x1 - 1 <= x <= x2 + 1 and y1 - 1 <= y <= y2 + 1, (les["label"], x, y))

    def test_connected_lesions_stay_two_polygons(self):
        r = annotate.preannotate(self.p, CONNECTED)
        doc = _doc(r["json_path"])
        self.assertEqual(len(doc["shapes"]), 2)
        a, b = (np.array(s["points"], np.int32) for s in doc["shapes"])
        self.assertNotEqual(a.tolist(), b.tolist())
        # 掩膜确实相交：两个病灶是连片的，不能被合并成一个
        ma, mb = (cv2.fillPoly(np.zeros((H, W), np.uint8), [p], 1) for p in (a, b))
        self.assertGreater(int((ma & mb).sum()), 0)

    def test_one_mask_file_per_lesion(self):
        r = annotate.preannotate(self.p, THREE)
        paths = [l["mask_path"] for l in r["lesions"]]
        self.assertEqual(len(set(paths)), 3)
        for mp in paths:
            self.assertTrue(Path(mp).is_file())

    def test_partial_when_one_lesion_has_no_contour(self):
        real = infer._stub_mask

        def fake(w, h, box=None):
            return np.zeros((h, w), np.uint8) if box and box[0] == 90 else real(w, h, box)

        with mock.patch.object(infer, "_stub_mask", side_effect=fake):
            r = annotate.preannotate(self.p, THREE)
        self.assertEqual((r["status"], r["n_shapes"], r["empty_lesions"]), ("partial", 2, [1]))
        self.assertEqual([s["label"] for s in _doc(r["json_path"])["shapes"]], ["mass", "mixed"])

    def test_all_empty_writes_nothing(self):
        with mock.patch.object(infer, "_stub_mask",
                               side_effect=lambda w, h, box=None: np.zeros((h, w), np.uint8)):
            r = annotate.preannotate(self.p, THREE)
        self.assertEqual((r["status"], r["json_path"]), ("empty_mask", None))
        self.assertFalse((self.p / "ref" / "ref_01.json").exists())
        self.assertFalse((self.p / "ref" / "_ai_original").exists())


class TestLabelVocabulary(_Case):
    def test_label_must_be_in_vocabulary(self):
        for bad in ("lesion", "Mass", "", "node", None):
            with self.subTest(label=bad), self.assertRaisesRegex(ValueError, "词表|label"):
                annotate.preannotate(self.p, [{"label": bad, "box": [10, 10, 60, 60]}])

    def test_label_has_no_default(self):
        with self.assertRaisesRegex(ValueError, "label"):
            annotate.preannotate(self.p, [{"box": [10, 10, 60, 60]}])

    def test_empty_or_malformed_lesions_rejected(self):
        for bad in ([], None, "mass", [None], [["mass"]]):
            with self.subTest(lesions=bad), self.assertRaises(ValueError):
                annotate.preannotate(self.p, bad)

    def test_nothing_written_on_rejection(self):
        with self.assertRaises(ValueError):
            annotate.preannotate(self.p, [*THREE, {"label": "lesion", "box": [1, 1, 5, 5]}])
        self.assertFalse((self.p / "ref" / "ref_01.json").exists())

    def test_save_annotation_labels(self):
        img = self.p / "img_000.jpg"
        sq = [[10, 10], [50, 10], [50, 50]]
        with self.assertRaisesRegex(ValueError, "一致"):
            labelme_io.save_annotation(self.p, img, [sq, sq], labels=["mass"])
        with self.assertRaisesRegex(ValueError, "词表"):
            labelme_io.save_annotation(self.p, img, [sq], labels=["lesion"],
                                       allowed_labels=labelme_io.LABELS)
        self.assertFalse(img.with_suffix(".json").exists())
        out = labelme_io.save_annotation(self.p, img, [sq, sq], labels=["mass", "cystic"],
                                         allowed_labels=labelme_io.LABELS)
        self.assertEqual([s["label"] for s in _doc(out)["shapes"]], ["mass", "cystic"])


class TestBoxRange(_Case):
    def test_out_of_image_boxes_rejected(self):
        cases = {
            "x2 超宽": [10, 10, W + 1, 60],
            "y2 超高": [10, 10, 60, H + 1],
            "负坐标": [-1, 10, 60, 60],
            "零面积": [10, 10, 10, 60],
            "x1>x2": [60, 10, 10, 60],
        }
        for name, box in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                annotate.preannotate(self.p, [{"label": "mass", "box": box}])
            self.assertFalse((self.p / "ref" / "ref_01.json").exists())

    def test_box_exactly_on_canvas_edge_is_ok(self):
        r = annotate.preannotate(self.p, [{"label": "mass", "box": [0, 0, W, H]}])
        self.assertEqual(r["status"], "saved")

    def test_medsam2_requires_every_box(self):
        with mock.patch.dict(os.environ, {"US_BACKEND": "medsam2"}):
            with self.assertRaisesRegex(ValueError, "box"):
                annotate.preannotate(self.p, [THREE[0], {"label": "cystic"}])


class TestMaskToPolygon(unittest.TestCase):
    def test_largest_contour_kept_fragments_counted(self):
        m = np.zeros((100, 200), np.uint8)
        cv2.rectangle(m, (10, 10), (80, 60), 1, -1)
        cv2.rectangle(m, (120, 70), (126, 76), 1, -1)       # 小碎块
        poly, dropped = labelme_io.mask_to_polygon(m)
        self.assertEqual(dropped, 1)
        xs = [p[0] for p in poly]
        self.assertLessEqual(max(xs), 81)

    def test_blank_mask(self):
        self.assertEqual(labelme_io.mask_to_polygon(np.zeros((10, 10), np.uint8)), (None, 0))


class TestCLI(_Case):
    def _run(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["us-copilot", *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main()
                code = 0
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 1
                err.write(str(e.code) if not isinstance(e.code, int) else "")
        return code, out.getvalue(), err.getvalue()

    def test_repeated_lesion_flags(self):
        code, out, _ = self._run("preannotate", "P900",
                                 "--lesion", "mass:10,10,70,60", "--lesion", "cystic:90,15,130,45")
        self.assertEqual(code, 0, out)
        self.assertIn("2 个多边形", out)
        self.assertEqual([s["label"] for s in _doc(self.p / "ref" / "ref_01.json")["shapes"]],
                         ["mass", "cystic"])

    def test_single_lesion_shorthand(self):
        code, out, _ = self._run("preannotate", "P900", "--label", "mixed", "--box", "10,10,70,60")
        self.assertEqual(code, 0, out)
        self.assertEqual([s["label"] for s in _doc(self.p / "ref" / "ref_01.json")["shapes"]], ["mixed"])

    def test_missing_label_stops_with_hint(self):
        code, _, err = self._run("preannotate", "P900", "--box", "10,10,70,60")
        self.assertEqual(code, 1)
        self.assertIn("mass/cystic/mixed", err)
        self.assertFalse((self.p / "ref" / "ref_01.json").exists())

    def test_parse_errors(self):
        ns = lambda **kw: Namespace(**{"lesion": None, "box": None, "label": None, **kw})  # noqa: E731
        for bad in (ns(lesion=["mass:1,2,3"]), ns(lesion=["mass:a,b,c,d"]),
                    ns(lesion=["mass:1,2,3,4"], label="mass"), ns(box="1,2,3,4")):
            with self.subTest(args=vars(bad)), self.assertRaises(ValueError):
                cli._parse_lesions(bad)
        self.assertEqual(cli._parse_lesions(ns(lesion=["cystic"])), [{"label": "cystic", "box": None}])


class TestMCPMultiLesion(_Case):
    def _call(self, name, args):
        import anyio
        from mcp import Client
        sys.path.insert(0, str(ROOT / "mcp_server"))
        sys.modules.pop("server", None)
        import server

        async def go():
            async with Client(server.mcp) as c:
                return await c.call_tool(name, args)
        return anyio.run(go)

    @staticmethod
    def _is_error(res) -> bool:
        return bool(getattr(res, "is_error", getattr(res, "isError", False)))

    def test_three_lesions(self):
        res = self._call("preannotate", {"pid": "P900", "lesions": THREE})
        self.assertFalse(self._is_error(res))
        self.assertEqual(len(_doc(self.p / "ref" / "ref_01.json")["shapes"]), 3)

    def test_bad_label_reason_visible_to_model(self):
        res = self._call("preannotate", {"pid": "P900",
                                         "lesions": [{"label": "lesion", "box": [10, 10, 60, 60]}]})
        self.assertTrue(self._is_error(res))
        self.assertIn("词表", str(res))

    def test_save_annotation_requires_labels(self):
        sq = [[10, 10], [50, 10], [50, 50]]
        ok = self._call("save_annotation", {"pid": "P900", "image": str(self.p / "img_000.jpg"),
                                            "polygons": [sq], "labels": ["cystic"]})
        self.assertFalse(self._is_error(ok))
        bad = self._call("save_annotation", {"pid": "P900", "image": str(self.p / "img_001.jpg"),
                                             "polygons": [sq], "labels": ["lesion"]})
        self.assertTrue(self._is_error(bad))


class TestRecycleMultiLesion(_Case):
    def test_editing_one_of_three_shapes_is_one_correction(self):
        r = annotate.preannotate(self.p, THREE)
        cur = Path(r["json_path"])
        doc = _doc(cur)
        doc["shapes"][1]["points"] = [[x + 2, y + 2] for x, y in doc["shapes"][1]["points"]]
        cur.write_text(json.dumps(doc))
        res = recycle.recycle(self.p)
        self.assertEqual(res["n"], 1)
        self.assertGreater(res["records"][0]["px_changed"], 0)

    def test_label_only_change_is_still_a_correction(self):
        r = annotate.preannotate(self.p, THREE)
        cur = Path(r["json_path"])
        doc = _doc(cur)
        doc["shapes"][0]["label"] = "mixed"
        cur.write_text(json.dumps(doc))
        res = recycle.recycle(self.p)
        self.assertEqual(res["n"], 1)
        self.assertEqual(recycle.recycle(self.p)["n"], 0)


@unittest.skipUnless(os.environ.get("US_TEST_MEDSAM2") == "1", "设 US_TEST_MEDSAM2=1 才跑真模型")
class TestRealMedSAM2(unittest.TestCase):
    """真模型冒烟：只验证多框推理的形状/个数/坐标系，不评价分割质量（合成图没有病灶）。"""

    def test_multi_box_shapes(self):
        from us_copilot_core import medsam2_backend as mb
        with tempfile.TemporaryDirectory() as t:
            img = np.full((H, W, 3), 60, np.uint8)
            cv2.circle(img, (40, 35), 22, (200, 200, 200), -1)
            cv2.circle(img, (160, 50), 18, (200, 200, 200), -1)
            p = Path(t) / "a.jpg"
            cv2.imwrite(str(p), img)
            masks = mb.predict_masks(p, [(10, 5, 70, 65), (135, 25, 185, 75)])
        self.assertEqual(len(masks), 2)
        for m in masks:
            self.assertEqual(m.shape, (H, W))
            self.assertTrue(set(np.unique(m)) <= {0, 1})
        self.assertGreater(int(masks[0].sum()), 0)
        self.assertGreater(int(masks[1].sum()), 0)
        self.assertEqual(int(masks[0][:, 100:].sum()), 0, "第一个框的掩膜不应跑到右半边")


if __name__ == "__main__":
    unittest.main()
