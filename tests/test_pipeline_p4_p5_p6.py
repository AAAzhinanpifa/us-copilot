"""P4 两标记机器出框 / P5 非超声图闸门 / P6 轮廓抽稀固化测试。

全部 tmp_path 合成图（cv2 灰底+亮椭圆/白底文字/大黑边），禁用真实患者目录与真实权重。
定位器用 mock 的 localizer.predict_candidates（不依赖 torch/真实 checkpoint）。
规则来源：docs/一键标注流水线_入口与分流规则_20261123.md 顶部 2026-11-24 规格更新 + §3A/§3F。

用法：python -m pytest tests/test_pipeline_p4_p5_p6.py -q
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_folder_pipeline import CLEAN, CROSS2, make_base, write_twin_folder  # noqa: E402
from test_p0 import MASS, make_patient  # noqa: E402

from us_copilot_core import annotate, folder_pipeline, labelme_io, localizer, pipeline_review  # noqa: E402
from us_copilot_core import twin_matching  # noqa: E402

BOX = [200, 150, 450, 330]
MACHINE = [{"box": BOX, "score": 0.8, "source": "machine_box", "threshold": 0.5}]


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self._env = mock.patch.dict(os.environ, {"US_BACKEND": "stub"})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()


def text_report_image(w=640, h=480):
    """白底黑字的 DICOM SR 文字报告截图（带噪声，ROI 建议仍能给出区域）。"""
    rng = np.random.default_rng(11)
    img = np.clip(242 + rng.normal(0, 14, (h, w)), 0, 255).astype(np.uint8)
    img = np.repeat(img[..., None], 3, axis=2)
    for i, line in enumerate(("ULTRASOUND REPORT", "Name: Test", "Findings: ...", "Impression: ...")):
        cv2.putText(img, line, (40, 80 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    return img


def big_black_border_image(w=640, h=480):
    """整图近黑+少量纹理（仍能让 ROI 建议成功），模拟大黑边/空图。"""
    rng = np.random.default_rng(12)
    gray = np.clip(18 + rng.normal(0, 14, (h, w)), 0, 255).astype(np.uint8)
    img = np.repeat(gray[..., None], 3, axis=2)
    img[200:300, 250:350] = make_base()[200:300, 250:350]
    return img


class TestNonUltrasoundHint(_Case):
    def test_text_report_hint_only(self):
        s = twin_matching.non_ultrasound_screen(
            text_report_image())
        self.assertEqual(s["status"], "exclude_non_ultrasound")
        self.assertEqual(s["reason"], "bright_text_report")
        self.assertGreater(s["bright_frac"], 0.25)

    def test_big_black_border_hint_only(self):
        s = twin_matching.non_ultrasound_screen(
            big_black_border_image())
        self.assertEqual(s["status"], "exclude_non_ultrasound")
        self.assertEqual(s["reason"], "dark_border_or_blank")
        self.assertGreater(s["dark_frac"], 0.70)

    def test_normal_ultrasound_not_flagged(self):
        s = twin_matching.non_ultrasound_screen(make_base())
        self.assertEqual(s["status"], "pass")
        self.assertLess(s["bright_frac"], 0.15)
        self.assertLess(s["dark_frac"], 0.55)

    def test_bright_suspect_hint(self):
        img = make_base()
        cv2.rectangle(img, (150, 120), (410, 320), (240, 240, 240), -1)   # 亮块 ~16.9%
        s = twin_matching.non_ultrasound_screen(img)
        self.assertEqual(s["status"], "needs_review")
        self.assertEqual(s["reason"], "bright_suspect")

    def test_run_folder_keeps_image_and_writes_hint(self):
        # 撤销自动排除：文字报告/黑边图照常走 ROI / 配对 / 定位，只写 hint；
        # P204 20211027140307444 全图暗 0.7201 被旧闸门误杀，实际有病灶。
        folder = write_twin_folder(self.root / "P970", CROSS2)
        cv2.imwrite(str(folder / "report_screenshot.png"), text_report_image())
        cv2.imwrite(str(folder / "black_frame.png"), big_black_border_image())
        r = folder_pipeline.run_folder(folder, self.root / "out")
        self.assertEqual(r["excluded_non_ultrasound"], [])          # 字段兼容但恒空
        hints = {h["image"]: h["screen"]["reason"] for h in r["non_ultrasound_hint"]}
        self.assertEqual(hints, {"report_screenshot.png": "bright_text_report",
                                 "black_frame.png": "dark_border_or_blank"})
        self.assertTrue((folder / "report_screenshot.png").exists())   # 不删原图
        roi_images = {e["image"] for e in r["roi"]}
        self.assertIn("report_screenshot.png", roi_images)            # 照常进 ROI
        self.assertIn("black_frame.png", roi_images)
        self.assertEqual(len(r["two_marks_pending"]), 1)
        self.assertEqual(r["status"], "two_marks_pending")


class TestSegmentTwoMarks(_Case):
    def run_two_marks(self, name="P971"):
        folder = write_twin_folder(self.root / name, CROSS2)
        r = folder_pipeline.run_folder(folder, self.root / "reports" / name)
        self.assertEqual(r["status"], "two_marks_pending")
        return folder, r, Path(r["report_path"])

    def test_machine_box_direct_draft_with_separate_sources(self):
        folder, r, rp = self.run_two_marks()
        with mock.patch.object(localizer, "predict_candidates", return_value=MACHINE) as pc:
            s = pipeline_review.segment_two_marks(rp, "mass", checkpoint="/fake/best.pth",
                                                  allow_external_write=True)
        self.assertEqual((s["n_attempted"], s["n_segmented"], s["n_no_candidate"]), (1, 1, 0))
        t = json.loads(rp.read_text())["two_marks_pending"][0]
        self.assertEqual(t["state"], "needs_final_review")          # 机器草稿待终审
        self.assertEqual(t["machine_box"]["source"], "machine_box")
        self.assertEqual(t["machine_box"]["box"], BOX)
        self.assertEqual(t["machine_box"]["checkpoint"], "best.pth")
        self.assertEqual(t["segment_result"]["backend"], "stub")
        self.assertTrue(t["segmented"])
        js = (folder / CLEAN).with_suffix(".json")
        self.assertTrue(js.exists())
        # 框来自定位器调用，绝不是两点对角线外接框
        self.assertNotEqual(t["machine_box"]["box"], [240, 240, 400, 240])
        self.assertGreaterEqual(t["machine_box"]["box"][3] - t["machine_box"]["box"][1], 20)
        # 调用的 target 是无十字孪生帧，且显式传了 checkpoint
        args, kwargs = pc.call_args
        self.assertEqual(Path(args[0]).name, CLEAN)
        self.assertEqual(args[1], "/fake/best.pth")
        # 幂等：重跑不再 attempt、不覆盖
        before = js.read_bytes()
        s2 = pipeline_review.segment_two_marks(rp, "mass", checkpoint="/fake/best.pth",
                                               allow_external_write=True)
        self.assertEqual(s2["n_attempted"], 0)
        self.assertEqual(js.read_bytes(), before)

    def test_no_candidate_is_needs_review_not_no_lesion(self):
        _, r, rp = self.run_two_marks("P972")
        with mock.patch.object(localizer, "predict_candidates", return_value=[]):
            s = pipeline_review.segment_two_marks(rp, "mass", checkpoint="/fake/best.pth",
                                                  allow_external_write=True)
        self.assertEqual((s["n_segmented"], s["n_no_candidate"]), (0, 1))
        doc = json.loads(rp.read_text())
        t = doc["two_marks_pending"][0]
        self.assertEqual(t["state"], "needs_review")                # 机器无候选 ≠ 无病灶
        self.assertNotEqual(t["state"], "no_lesion")
        self.assertFalse(t.get("segmented", False))
        self.assertTrue(any("two_marks_no_localizer_candidate" in reason
                            for n in doc["needs_review"] for reason in n["reasons"]))

    def test_degenerate_candidate_box_rejected(self):
        _, r, rp = self.run_two_marks("P973")
        thin = [{"box": [100, 100, 300, 110], "score": 0.9, "source": "machine_box"}]  # 高 10px
        with mock.patch.object(localizer, "predict_candidates", return_value=thin):
            s = pipeline_review.segment_two_marks(rp, "mass", checkpoint="/fake/best.pth",
                                                  allow_external_write=True)
        self.assertEqual((s["n_segmented"], s["n_no_candidate"]), (0, 1))
        self.assertFalse((self.root / "P973" / CLEAN).with_suffix(".json").exists())

    def test_endpoints_only_rank_candidates_not_build_box(self):
        _, r, rp = self.run_two_marks("P974")
        near = {"box": [230, 220, 420, 350], "score": 0.6, "source": "machine_box"}   # 靠近端点
        far = {"box": [40, 40, 120, 120], "score": 0.95, "source": "machine_box"}      # 远端高分
        with mock.patch.object(localizer, "predict_candidates", return_value=[far, near]):
            pipeline_review.segment_two_marks(rp, "mass", checkpoint="/fake/best.pth",
                                              allow_external_write=True)
        t = json.loads(rp.read_text())["two_marks_pending"][0]
        self.assertEqual(t["machine_box"]["box"], near["box"])       # 端点只作排序参考
        self.assertEqual(t["machine_box"]["n_candidates"], 2)
        self.assertEqual(t["endpoints"], [[240, 240], [400, 240]])   # 端点原样保留作提示

    def test_existing_json_and_human_box_not_overwritten(self):
        folder, r, rp = self.run_two_marks("P975")
        measured = r["two_marks_pending"][0]["measured"]
        pipeline_review.save_human_box(rp, measured, BOX, confirmed=True, reviewer="星宇")
        js = (folder / CLEAN).with_suffix(".json")
        js.write_text('{"human": "edit"}', encoding="utf-8")
        with mock.patch.object(localizer, "predict_candidates", return_value=MACHINE):
            s = pipeline_review.segment_two_marks(rp, "mass", checkpoint="/fake/best.pth",
                                                  allow_external_write=True)
        self.assertEqual(s["n_skipped_existing"], 1)
        self.assertEqual(js.read_text(encoding="utf-8"), '{"human": "edit"}')
        t = json.loads(rp.read_text())["two_marks_pending"][0]
        self.assertEqual(t["human_box"]["box"], BOX)                 # 人拉框分离留痕
        self.assertEqual(t["human_box"]["source"], "human_box")
        self.assertEqual(t["machine_box"]["source"], "machine_box")
        self.assertEqual(t["state"], "needs_final_review")

    def test_checkpoint_and_write_protection_required(self):
        _, r, rp = self.run_two_marks("P976")
        with self.assertRaises(ValueError):
            pipeline_review.segment_two_marks(rp, "mass", checkpoint=None,
                                              allow_external_write=True)
        with self.assertRaises(ValueError):
            pipeline_review.segment_two_marks(rp, "", checkpoint="/fake/best.pth",
                                              allow_external_write=True)
        with self.assertRaises(ValueError):                          # tmp 目录不在 data/patients/
            pipeline_review.segment_two_marks(rp, "mass", checkpoint="/fake/best.pth")
        self.assertEqual(list((self.root / "P976").glob("*.json")), [])


class TestSimplifyPolygon(_Case):
    def ellipse_points(self, n=72, cx=320, cy=240, rx=110, ry=80):
        return [[cx + rx * np.cos(t), cy + ry * np.sin(t)]
                for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]

    def test_equidistant_resample_and_iou(self):
        raw = self.ellipse_points()
        out = labelme_io.simplify_polygon(raw)
        self.assertEqual(len(out), 20)
        self.assertTrue(all(len(p) == 2 for p in out))
        # 顶点在原轮廓上：到原轮廓的有向距离近似为 0
        cnt = np.array(raw, np.float32).reshape(-1, 1, 2)
        for x, y in out:
            self.assertLess(abs(cv2.pointPolygonTest(cnt, (float(x), float(y)), True)), 1.0)
        # IoU ≥ 0.93（等弧长 20 点对椭圆的面积损失很小）
        a = np.zeros((480, 640), np.uint8)
        b = np.zeros((480, 640), np.uint8)
        cv2.fillPoly(a, [np.array(raw, np.int32)], 1)
        cv2.fillPoly(b, [np.array(out, np.int32)], 1)
        iou = int((a & b).sum()) / int((a | b).sum())
        self.assertGreaterEqual(iou, 0.93)

    def test_short_polygon_unchanged(self):
        raw = self.ellipse_points(n=12)
        self.assertEqual(labelme_io.simplify_polygon(raw), raw)

    def test_preannotate_writes_simplified_and_baseline_in_sync(self):
        patient = make_patient(self.root, "P977")
        r = annotate.preannotate(patient, MASS)
        doc = json.loads(Path(r["json_path"]).read_text(encoding="utf-8"))
        base = json.loads((patient / "ref" / "_ai_original" / "ref_01.json").read_text(encoding="utf-8"))
        for s in doc["shapes"]:
            self.assertLessEqual(len(s["points"]), 25)       # 新草稿点数 ≤25
            self.assertGreaterEqual(len(s["points"]), 3)
        # _ai_original 与当前 JSON 顶点完全一致：recycle 不会把抽稀记成人工修正
        self.assertEqual([s["points"] for s in doc["shapes"]],
                         [s["points"] for s in base["shapes"]])
        # lesions 留痕抽稀前后点数
        self.assertIn("n_points_raw", r["lesions"][0])
        self.assertEqual(r["lesions"][0]["n_points"], len(doc["shapes"][0]["points"]))
        # 抽稀不覆盖已有人工 JSON
        with self.assertRaises(FileExistsError):
            annotate.preannotate(patient, MASS)

    def test_segment_unprompted_also_simplified(self):
        # segment_unprompted 走 preannotate：出口同样抽稀且基线同步
        from test_unprompted_review import IMG_NAME, _Case as UCase  # noqa: F401
        d = self.root / "P978"
        d.mkdir()
        cv2.imwrite(str(d / IMG_NAME), make_base())
        rp_dir = self.root / "reports" / "P978"
        rp_dir.mkdir(parents=True)
        report = {"folder_id": "P978", "source_dir": str(d), "status": "no_twin",
                  "roi": [{"image": IMG_NAME, "roi": [40, 40, 600, 440]}], "pairs": [],
                  "two_marks_pending": [], "four_marks_drafts": [], "no_twin": [IMG_NAME],
                  "needs_review": [], "unprompted_candidates": [
                      {"id": "c1", "image": str(d / IMG_NAME), "box": BOX, "score": 0.8,
                       "source": "machine_box", "state": "machine_candidate", "history": []}]}
        rp = rp_dir / "report.json"
        rp.write_text(json.dumps(report), encoding="utf-8")
        pipeline_review.segment_unprompted(rp, "mass", allow_external_write=True)
        doc = json.loads((d / IMG_NAME.replace(".png", ".json")).read_text())
        for s in doc["shapes"]:
            self.assertLessEqual(len(s["points"]), 25)
        base = json.loads((d / "_ai_original" / IMG_NAME.replace(".png", ".json")).read_text())
        self.assertEqual([s["points"] for s in doc["shapes"]],
                         [s["points"] for s in base["shapes"]])


if __name__ == "__main__":
    unittest.main()
