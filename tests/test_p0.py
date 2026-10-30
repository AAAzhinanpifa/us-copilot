"""P0 修复批次回归测试。全部在临时目录里用合成患者跑，不碰 data/。

用法：python -m unittest discover -s tests -v
"""
import importlib.util
import json
import os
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

from us_copilot_core import annotate, flywheel, infer, labelme_io, recycle  # noqa: E402
from us_copilot_core import report as report_mod  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "selfcheck", ROOT / "skill" / "us-annotate" / "scripts" / "selfcheck.py")
selfcheck = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(selfcheck)

W, H = 200, 100
MASS = [{"label": "mass"}]   # stub 后端无框的单病灶，仅链路验证
FAKE_NAME = "Name: Zhang San  ID: 0000001"


def make_patient(root: Path, pid: str, n_images: int = 3, with_ref: bool = True) -> Path:
    d = root / pid
    d.mkdir(parents=True)
    img = np.full((H, W, 3), 60, np.uint8)
    for i in range(n_images):
        cv2.imwrite(str(d / f"img_{i:03d}.jpg"), img)
    if with_ref:
        (d / "ref").mkdir()
        cv2.imwrite(str(d / "ref" / "ref_01.jpg"), img)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), FAKE_NAME)
    page.insert_text((50, 90), "Findings")
    page.insert_text((50, 110), "Hypoechoic mass at 1 o'clock, 4.0 x 3.3 cm.")
    doc.save(str(d / "report.pdf"))
    return d


def doc_with(points, w=W, h=H, **over) -> dict:
    d = {"version": "5.0.1", "flags": {},
         "shapes": [{"label": "mass", "points": points, "shape_type": "polygon",
                     "group_id": None, "flags": {}}],
         "imagePath": "img_000.jpg", "imageData": None,
         "imageHeight": h, "imageWidth": w}
    d.update(over)
    return d


SQUARE = [[10, 10], [50, 10], [50, 50], [10, 50]]

# (名称, 文档, 期望错误子串；None 表示应 PASS)
VALIDATION_CASES = [
    ("合法多边形", doc_with(SQUARE), None),
    ("右下角最后一个像素合法", doc_with([[0, 0], [W - 1, 0], [W - 1, H - 1]]), None),
    ("x 等于宽度越界", doc_with([[0, 0], [W, 0], [W - 1, H - 1]]), "坐标越界"),
    ("y 等于高度越界", doc_with([[0, 0], [10, H], [5, 5]]), "坐标越界"),
    ("远超画布越界", doc_with([[0, 0], [10**6, 5], [5, 5]]), "坐标越界"),
    ("负坐标越界", doc_with([[-1, 0], [10, 5], [5, 5]]), "坐标越界"),
    ("NaN 坐标", doc_with([[float("nan"), 0], [10, 5], [5, 5]]), "非法坐标点"),
    ("字符串坐标", doc_with([["1", 0], [10, 5], [5, 5]]), "非法坐标点"),
    ("三元坐标", doc_with([[1, 0, 0], [10, 5], [5, 5]]), "非法坐标点"),
    ("点数不足", doc_with([[0, 0], [10, 5]]), "点数<3"),
    ("shapes 为空", doc_with(SQUARE, shapes=[]), "shapes 为空"),
    ("label 为空", doc_with(SQUARE, shapes=[{"label": "", "points": SQUARE}]), "label 为空"),
    ("宽度为 0", doc_with(SQUARE, imageWidth=0), "imageWidth 必须是正整数"),
    ("imagePath 含目录", doc_with(SQUARE, imagePath="a/img.jpg"), "纯文件名"),
]


class TestValidation(unittest.TestCase):
    """P0-4：越界坐标必须报错；core 与 Skill 自检规则一致。"""

    def test_table(self):
        for name, doc, expect in VALIDATION_CASES:
            for impl_name, impl in (("core", labelme_io.validate_labelme),
                                    ("selfcheck", selfcheck.check_doc)):
                with self.subTest(case=name, impl=impl_name):
                    errs = impl(doc)
                    if expect is None:
                        self.assertEqual(errs, [])
                    else:
                        self.assertTrue(any(expect in e for e in errs), errs)

    def test_missing_size_fields(self):
        doc = doc_with(SQUARE)
        del doc["imageWidth"]
        for impl in (labelme_io.validate_labelme, selfcheck.check_doc):
            self.assertIn("缺字段 imageWidth", impl(doc))


class _PatientCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.p = make_patient(self.root, "P900")
        self._env = mock.patch.dict(os.environ, {"US_BACKEND": "stub"})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()


class TestPreannotateChain(_PatientCase):
    """P0-1：推理 → labelme JSON → 校验 → 原子保存 + AI 基线，CLI/MCP 共用。"""

    def test_default_only_ref_frame(self):
        r = annotate.preannotate(self.p, MASS)
        self.assertEqual(r["status"], "saved")
        ref_json = self.p / "ref" / "ref_01.json"
        self.assertEqual(Path(r["json_path"]), ref_json)
        self.assertEqual(labelme_io.validate_labelme(json.loads(ref_json.read_text())), [])
        self.assertTrue((self.p / "ref" / "_ai_original" / "ref_01.json").exists())
        self.assertEqual(list(self.p.glob("img_*.json")), [], "缺省 image 不应扫全部图")

    def test_explicit_image_and_box(self):
        r = annotate.preannotate(self.p, [{"label": "mass", "box": [20, 10, 120, 80]}],
                                 image=self.p / "img_001.jpg")
        doc = json.loads(Path(r["json_path"]).read_text())
        self.assertEqual({s["label"] for s in doc["shapes"]}, {"mass"})
        self.assertTrue((self.p / "_ai_original" / "img_001.json").exists())

    def test_existing_json_not_overwritten(self):
        annotate.preannotate(self.p, MASS)
        with self.assertRaises(FileExistsError):
            annotate.preannotate(self.p, MASS)
        annotate.preannotate(self.p, MASS, overwrite=True)

    def test_no_reference_stops(self):
        p2 = make_patient(self.root, "P901", with_ref=False)
        with self.assertRaises(annotate.NoReferenceError):
            annotate.preannotate(p2, MASS)
        with self.assertRaises(annotate.NoReferenceError):
            annotate.preannotate(p2, MASS, image=p2 / "img_000.jpg")

    def test_image_outside_patient_rejected(self):
        other = make_patient(self.root, "P902")
        with self.assertRaises(ValueError):
            annotate.preannotate(self.p, MASS, image=other / "img_000.jpg")

    def test_bad_box_rejected(self):
        for box in ([1, 2, 3], [50, 10, 20, 80]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                annotate.preannotate(self.p, [{"label": "mass", "box": box}])

    def test_medsam2_requires_box_before_loading_model(self):
        with mock.patch.dict(os.environ, {"US_BACKEND": "medsam2"}):
            with self.assertRaisesRegex(ValueError, "box"):
                annotate.preannotate(self.p, MASS)

    def test_unknown_backend_rejected(self):
        with mock.patch.dict(os.environ, {"US_BACKEND": "medsam3"}):
            with self.assertRaisesRegex(ValueError, "未知推理后端"):
                infer.get_backend()
            with self.assertRaises(ValueError):
                annotate.preannotate(self.p, MASS)

    def test_imwrite_failure_raises(self):
        with mock.patch.object(infer.cv2, "imwrite", return_value=False):
            with self.assertRaisesRegex(IOError, "掩膜写入失败"):
                annotate.preannotate(self.p, MASS)

    def test_invalid_polygon_not_written(self):
        img = self.p / "img_002.jpg"
        with self.assertRaises(ValueError):
            labelme_io.save_annotation(self.p, img, [[[0, 0], [W, 0], [5, 5]]])
        self.assertFalse(img.with_suffix(".json").exists())
        self.assertEqual(list(self.p.glob(".*.tmp")), [])


def _shrink(json_path: Path, factor: float) -> None:
    doc = json.loads(json_path.read_text())
    for s in doc["shapes"]:
        xs = [x for x, _ in s["points"]]
        ys = [y for _, y in s["points"]]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        s["points"] = [[cx + (x - cx) * factor, cy + (y - cy) * factor] for x, y in s["points"]]
    json_path.write_text(json.dumps(doc))


def _n_records(d: Path) -> int:
    log = d / "_corrections.jsonl"
    return len(log.read_text().splitlines()) if log.exists() else 0


class TestRecycle(_PatientCase):
    """P0-5：回收幂等；参照帧（ref/_ai_original）的修正也能回收。"""

    def test_ai_write_alone_is_not_correction(self):
        annotate.preannotate(self.p, MASS)
        self.assertEqual(recycle.recycle(self.p)["n"], 0)

    def test_idempotent_and_ref_baseline_found(self):
        r = annotate.preannotate(self.p, MASS)
        _shrink(Path(r["json_path"]), 0.75)
        self.assertEqual(recycle.recycle(self.p)["n"], 1)
        again = recycle.recycle(self.p)
        self.assertEqual(again["n"], 0)
        self.assertEqual(again["n_already_recycled"], 1)
        self.assertEqual(_n_records(self.p), 1)

    def test_second_edit_counts_again(self):
        r = annotate.preannotate(self.p, MASS)
        _shrink(Path(r["json_path"]), 0.75)
        recycle.recycle(self.p)
        _shrink(Path(r["json_path"]), 0.8)
        self.assertEqual(recycle.recycle(self.p)["n"], 1)
        self.assertEqual(_n_records(self.p), 2)

    def test_log_correction_then_recycle_no_double_count(self):
        r = annotate.preannotate(self.p, MASS, image=self.p / "img_000.jpg")
        cur = Path(r["json_path"])
        _shrink(cur, 0.75)
        recycle.log_correction(self.p, cur, str(self.p / "_ai_original" / cur.name), str(cur))
        self.assertEqual(recycle.recycle(self.p)["n"], 0)
        self.assertEqual(_n_records(self.p), 1)


class TestFlywheel(unittest.TestCase):
    """P0-5：冷启动取时间最早的一笔，而不是文件里的第一行。"""

    def test_cold_start_uses_earliest_ts(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "P900"
            d.mkdir()
            rows = [{"px_changed": 30, "ts": "2026-10-26T10:00:03"},
                    {"px_changed": 10, "ts": "2026-10-26T10:00:01"},
                    {"px_changed": 20, "ts": "2026-10-26T10:00:02"}]
            (d / "_corrections.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            c = flywheel.build_curves(t)
            self.assertEqual(c["cold_start"]["P900"], 10)
            self.assertEqual(c["within_patient"]["P900"], [10, 20, 30])


class TestReportPrivacy(_PatientCase):
    """P0-7：read_report 默认摘要化，不回含身份信息的全文。"""

    def test_default_summary(self):
        rep = report_mod.read_report(self.p)
        self.assertNotIn("text", rep)
        self.assertNotIn("Zhang San", json.dumps(rep))
        self.assertIn("mass", rep["findings"])
        self.assertGreater(rep["text_chars"], 0)

    def test_full_text_opt_in(self):
        rep = report_mod.read_report(self.p, full_text=True)
        self.assertIn("Zhang San", rep["text"])


class TestMCPAdapter(unittest.TestCase):
    """MCP 侧与 CLI 行为对齐：无参照报错而非 IndexError；preannotate 直接产出 JSON。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name).resolve()
        make_patient(cls.root, "P900")
        make_patient(cls.root, "P901", with_ref=False)
        cls._env = mock.patch.dict(os.environ, {"US_ROOT": str(cls.root), "US_BACKEND": "stub"})
        cls._env.start()
        sys.path.insert(0, str(ROOT / "mcp_server"))
        sys.modules.pop("server", None)
        import server
        cls.server = server

    @classmethod
    def tearDownClass(cls):
        cls._env.stop()
        cls._tmp.cleanup()

    def _call(self, name, args):
        import anyio
        from mcp import Client

        async def go():
            async with Client(self.server.mcp) as c:
                return await c.call_tool(name, args)
        return anyio.run(go)

    def test_preannotate_writes_json(self):
        res = self._call("preannotate", {"pid": "P900", "lesions": MASS})
        self.assertFalse(getattr(res, "is_error", getattr(res, "isError", False)))
        self.assertTrue((self.root / "P900" / "ref" / "ref_01.json").exists())

    def test_no_ref_is_clean_error(self):
        res = self._call("preannotate", {"pid": "P901", "lesions": MASS})
        self.assertTrue(getattr(res, "is_error", getattr(res, "isError", False)))
        text = str(res)
        self.assertIn("无参照图", text)
        self.assertNotIn("IndexError", text)

    def test_read_report_summary(self):
        res = self._call("read_report", {"pid": "P900"})
        self.assertNotIn("Zhang San", str(res))


if __name__ == "__main__":
    unittest.main()
