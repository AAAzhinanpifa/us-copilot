"""参照图提取 + 脱敏脚本。全部用合成数据，不碰 data/。"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from us_copilot_core import report  # noqa: E402


def _jpeg(w, h, seed) -> bytes:
    rng = np.random.default_rng(seed)       # 每张内容不同，避免 PDF 内部按内容去重
    ok, buf = cv2.imencode(".jpg", rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


def make_pdf(path: Path, sizes: list[tuple[int, int]]) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    for i, (w, h) in enumerate(sizes):
        page.insert_image(pymupdf.Rect(10, 10 + i * 60, 10 + w / 10, 10 + i * 60 + h / 10),
                          stream=_jpeg(w, h, i))
    page.insert_text((300, 700), "x")
    doc.save(path)


class TestExtractRefs(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name) / "P9"
        self.d.mkdir()

    def tearDown(self):
        self._t.cleanup()

    def test_exports_all_shapes_as_unconfirmed_candidates(self):
        # 真实报告的构成：logo / 两张 4:3 帧 / 640x640 方图
        make_pdf(self.d / "report.pdf", [(100, 55), (1024, 768), (1080, 810), (640, 640)])
        r = report.extract_ref_images(self.d)
        self.assertEqual(len(r["saved"]), 4)
        self.assertEqual((r["n_candidates"], r["n_rejected"]), (4, 0))
        sizes = [cv2.imread(p).shape[1::-1] for p in r["saved"]]
        self.assertEqual(sizes, [(100, 55), (1024, 768), (1080, 810), (640, 640)])
        self.assertTrue(all(Path(p).parent.name == "_ref_candidates" for p in r["saved"]))
        self.assertEqual(report.read_report(self.d)["ref_images"], [])

    def test_pixels_are_not_reencoded(self):
        make_pdf(self.d / "report.pdf", [(1024, 768)])
        p = report.extract_ref_images(self.d)["saved"][0]
        self.assertEqual(Path(p).read_bytes(), _jpeg(1024, 768, 0))

    def test_read_report_sees_extracted_refs(self):
        make_pdf(self.d / "report.pdf", [(1024, 768)])
        self.assertEqual(report.read_report(self.d)["ref_images"], [])
        report.extract_ref_images(self.d)
        self.assertEqual(report.read_report(self.d)["ref_images"], [])
        from us_copilot_core import reference
        p = reference.candidate_images(self.d)[0]["image"]
        reference.save_review(self.d, p, selected=True)
        self.assertEqual(len(report.read_report(self.d)["ref_images"]), 1)

    def test_refuses_to_clobber_existing_refs(self):
        make_pdf(self.d / "report.pdf", [(1024, 768)])
        (self.d / "ref").mkdir()
        hand = self.d / "ref" / "ref_01.jpg"
        hand.write_bytes(b"hand-made")
        report.extract_ref_images(self.d)
        self.assertEqual(hand.read_bytes(), b"hand-made")
        with self.assertRaisesRegex(ValueError, "不覆盖"):
            report.extract_ref_images(self.d, overwrite=True)
        self.assertEqual(hand.read_bytes(), b"hand-made")

    def test_no_pdf_and_no_candidates(self):
        with self.assertRaises(FileNotFoundError):
            report.extract_ref_images(self.d)
        make_pdf(self.d / "report.pdf", [(100, 55), (640, 640)])
        r = report.extract_ref_images(self.d)
        self.assertEqual(len(r["saved"]), 2)      # 小图/方图由人判断，不按尺寸猜内容


class TestDeidentify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("deid", ROOT / "scripts" / "deidentify.py")
        cls.deid = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.deid)

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.root = Path(self._t.name)
        self.src, self.dst = self.root / "0001(张三)", self.root / "out"
        (self.src / "data").mkdir(parents=True)

    def tearDown(self):
        self._t.cleanup()

    def test_strips_name_and_dedups_identical_copy_in_subdir(self):
        (self.src / "2025(张三).jpg").write_bytes(b"A")
        (self.src / "data" / "2025(张三).jpg").write_bytes(b"A")     # 真实数据里的重复副本
        (self.src / "2026(张三).jpg").write_bytes(b"B")
        self.deid.main(str(self.src), str(self.dst))
        self.assertEqual(sorted(p.name for p in self.dst.iterdir()), ["2025.jpg", "2026.jpg"])

    def test_same_name_different_content_is_an_error_not_overwrite(self):
        (self.src / "2025(张三).jpg").write_bytes(b"A")
        (self.src / "data" / "2025(张三).jpg").write_bytes(b"DIFFERENT")
        with self.assertRaises(SystemExit) as cm:
            self.deid.main(str(self.src), str(self.dst))
        self.assertNotIn("张三", str(cm.exception.code))             # 报错不泄露姓名
        self.assertEqual((self.dst / "2025.jpg").read_bytes(), b"A")  # 先到的没被覆盖

    def test_picks_up_images_in_subdirectory(self):
        (self.src / "data" / "2027(张三).jpg").write_bytes(b"C")
        self.deid.main(str(self.src), str(self.dst))
        self.assertTrue((self.dst / "2027.jpg").exists())


if __name__ == "__main__":
    unittest.main()
