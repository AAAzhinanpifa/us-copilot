"""文件夹级一键标注流水线回归测试（twin_matching + folder_pipeline + CLI + preannotate 兼容）。

全部用 tmp_path 合成图（cv2 画灰底噪声+亮椭圆），禁用真实患者目录当固件。
规则来源：docs/一键标注流水线_入口与分流规则_20261123.md §5 第 1–4 步。

用法：python -m pytest tests/test_folder_pipeline.py -q
"""
import contextlib
import io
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

from us_copilot_core import annotate, cli, folder_pipeline, labelme_io, twin_matching  # noqa: E402

W, H = 640, 480
CLEAN = "20250106151900133.png"      # 测量前孪生帧（15:19:00.133）
MEASURED = "20250106151910294.png"   # 带十字测量帧（15:19:10.294，晚 10s）
CROSS4 = [(220, 240), (420, 240), (320, 160), (320, 320)]   # 长短径四端点
CROSS4_BOX = [220, 160, 420, 320]
CROSS2 = [(240, 240), (400, 240)]    # 近水平两点径


def make_base(seed: int = 7) -> np.ndarray:
    """灰底噪声 + 亮椭圆病灶的合成超声图（PNG 无损，孪生帧背景逐像素一致）。"""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 15, (H, W)).astype(np.int16)
    base = np.clip(np.full((H, W, 3), 60, np.int16) + noise[..., None], 0, 255)
    base = base.astype(np.uint8)
    cv2.ellipse(base, (320, 240), (110, 80), 0, 0, 360, (150, 150, 150), -1)
    mask = np.zeros((H, W), np.uint8)
    cv2.ellipse(mask, (320, 240), (110, 80), 0, 0, 360, 255, -1)
    inner = (rng.normal(0, 10, (H, W)).astype(np.int16) * (mask > 0))[..., None]
    return np.clip(base.astype(np.int16) + inner, 0, 255).astype(np.uint8)


def draw_cross(img, cx, cy, r=12, broken=False, color=(255, 255, 255), thickness=2):
    if broken:  # 中心断开的斜向 ×：四个 ~9×9 小块
        for dx in (-1, 1):
            for dy in (-1, 1):
                cv2.line(img, (cx + dx * 4, cy + dy * 4), (cx + dx * r, cy + dy * r),
                         color, thickness)
    else:       # 水平垂直 +
        cv2.line(img, (cx - r, cy), (cx + r, cy), color, thickness)
        cv2.line(img, (cx, cy - r), (cx, cy + r), color, thickness)


def draw_plaque(img, cx, cy, size=30, color=(50, 90, 230)):
    """红/橙血流斑块（BGR；R-B>15 为暖色）。"""
    cv2.circle(img, (cx, cy), size // 2, color, -1)


def write_twin_folder(folder: Path, crosses, *, seed=7, broken=False,
                      plaque=None, base=None, measured_name=MEASURED, clean_name=CLEAN):
    folder.mkdir(parents=True, exist_ok=True)
    b = make_base(seed) if base is None else base.copy()
    if plaque:
        draw_plaque(b, *plaque[:2], size=plaque[2])
    clean = b.copy()
    measured = b.copy()
    for cx, cy in crosses:
        draw_cross(measured, cx, cy, broken=broken)
    cv2.imwrite(str(folder / clean_name), clean)
    cv2.imwrite(str(folder / measured_name), measured)
    return folder


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.out = self.root / "out"
        self._env = mock.patch.dict(os.environ, {"US_BACKEND": "stub"})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()


class TestColorScreen(_Case):
    def test_gray_and_cyan_pass(self):
        gray = make_base()
        self.assertEqual(twin_matching.color_screen(gray)["status"], "pass")
        cyan = make_base()
        draw_cross(cyan, 320, 240, color=(230, 230, 40))    # 青色 caliper 十字不算暖色
        self.assertEqual(twin_matching.color_screen(cyan)["status"], "pass")

    def test_warm_plaque_excluded(self):
        img = make_base()
        draw_plaque(img, 400, 300, size=90)
        s = twin_matching.color_screen(img)
        self.assertEqual(s["status"], "exclude_color")
        self.assertGreater(s["color_frac"], 0)
        self.assertGreaterEqual(s["warm_frac"], twin_matching.WARM_FRAC_EXCLUDE)
        self.assertIsNotNone(s["largest_blob_center"])


class TestFourMarks(_Case):
    def test_clean_measured_pair_four_marks_box(self):
        folder = write_twin_folder(self.root / "P900", CROSS4)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["status"], "completed")
        self.assertEqual(len(r["pairs"]), 1)
        p = r["pairs"][0]
        self.assertEqual(p["status"], "paired")
        self.assertEqual(p["classification"], "four_marks")
        self.assertTrue(p["measured"].endswith(MEASURED))    # measured = 时间晚者
        self.assertTrue(p["clean_twin"].endswith(CLEAN))
        self.assertGreater(p["diff"]["frac_gt12"], 0)        # 非逐像素相同 → 不是 duplicate
        self.assertEqual(len(r["four_marks_drafts"]), 1)
        draft = r["four_marks_drafts"][0]
        self.assertEqual(draft["box"], CROSS4_BOX)
        self.assertEqual(sorted(map(tuple, draft["centers"])), sorted(CROSS4))
        self.assertFalse(draft["segmented"])
        rep = json.loads(Path(r["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(rep["status"], "completed")         # 报告可追溯且可落盘
        self.assertEqual(rep["four_marks_drafts"][0]["box"], CROSS4_BOX)

    def test_broken_crosses_and_letters(self):
        # 中心断开的 × 聚合成一个标记；旁侧字母按大小/位置剔除为 text
        folder = write_twin_folder(self.root / "P901", CROSS4, broken=True)
        measured_path = folder / MEASURED
        img = cv2.imread(str(measured_path))
        cv2.putText(img, "A", (348, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imwrite(str(measured_path), img)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["status"], "completed")
        marks = r["pairs"][0]["marks"]
        kinds = [m["kind"] for m in marks]
        self.assertEqual(kinds.count("cross"), 4, kinds)
        self.assertEqual(r["pairs"][0]["n_cross_marks"], 4)
        self.assertEqual(r["four_marks_drafts"][0]["box"], CROSS4_BOX)

    def test_marks_centers_in_full_image_coords(self):
        folder = write_twin_folder(self.root / "P902", CROSS4)
        r = folder_pipeline.run_folder(folder, self.out)
        roi = r["pairs"][0]["roi"]
        for m in r["pairs"][0]["marks"]:
            if m["kind"] != "cross":
                continue
            cx, cy = m["center"]
            self.assertTrue(roi[0] <= cx < roi[2] and roi[1] <= cy < roi[3])
            for blk in m["blocks"]:      # blocks 也要还原到原图全坐标
                bx1, by1, bx2, by2 = blk["bbox"]
                self.assertTrue(bx1 <= cx <= bx2 and by1 <= cy <= by2)


class TestTwoMarks(_Case):
    def test_two_crosses_pending_no_box(self):
        folder = write_twin_folder(self.root / "P903", CROSS2)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["status"], "two_marks_pending")
        self.assertEqual(len(r["two_marks_pending"]), 1)
        entry = r["two_marks_pending"][0]
        self.assertEqual(sorted(map(tuple, entry["endpoints"])), sorted(CROSS2))
        self.assertNotIn("box", entry)                  # 两标记禁止组框
        self.assertEqual(r["four_marks_drafts"], [])
        self.assertEqual(r["pairs"][0]["classification"], "two_marks_pending")
        # 两标记永不自动分割：即使显式给 label 也不产 JSON
        folder2 = write_twin_folder(self.root / "P903b", CROSS2)
        r2 = folder_pipeline.run_folder(folder2, self.out / "b", segment=True, label="mass")
        self.assertEqual(r2["status"], "two_marks_pending")
        self.assertEqual(list(folder2.glob("*.json")), [])


class TestDuplicate(_Case):
    def test_identical_copies_are_duplicate_not_twin(self):
        base = make_base()
        folder = self.root / "P904"
        folder.mkdir()
        cv2.imwrite(str(folder / "20250106151900133.png"), base)
        cv2.imwrite(str(folder / "20250106151905133.png"), base.copy())
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(len(r["pairs"]), 1)
        p = r["pairs"][0]
        self.assertEqual(p["status"], "duplicate")       # 绝不算孪生
        self.assertIsNone(p["measured"])
        self.assertEqual(p["diff"]["frac_gt12"], 0)
        self.assertEqual(r["status"], "no_twin")         # 没有可靠孪生 → 整组停止
        self.assertEqual(r["four_marks_drafts"] + r["two_marks_pending"], [])
        self.assertEqual(list(folder.glob("*.json")), [])


class TestColorExclusion(_Case):
    def test_entry_color_screen_excludes_warm_plaque(self):
        folder = self.root / "P905"
        folder.mkdir()
        img = make_base()
        draw_plaque(img, 400, 300, size=90)
        cv2.imwrite(str(folder / CLEAN), img)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["status"], "no_twin")
        self.assertEqual([e["image"] for e in r["excluded_color"]], [CLEAN])
        self.assertEqual(r["excluded_color"][0]["stage"], "entry")
        self.assertEqual(r["pairs"], [])
        self.assertTrue((folder / CLEAN).exists())       # 只写报告，不删原图

    def test_colored_twins_blocked_by_post_pair_guard(self):
        # 两张同为彩色孪生：差分只剩十字骗过稀疏判据，由双保险挡成 exclude_color
        # （斑块小于入口阈值，入口放行 → 只能靠配对后的色度复核挡住）
        folder = write_twin_folder(self.root / "P906", CROSS4, plaque=(400, 300, 24))
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["pairs"][0]["classification"], "exclude_color")
        self.assertEqual(r["pairs"][0]["color_guard"]["status"], "exclude_color")
        excluded = sorted(e["image"] for e in r["excluded_color"])
        self.assertEqual(excluded, sorted([CLEAN, MEASURED]))
        self.assertTrue(all(e["stage"] == "post_pair" for e in r["excluded_color"]))
        self.assertEqual(r["four_marks_drafts"] + r["two_marks_pending"], [])
        self.assertEqual(r["status"], "no_twin")


class TestNoTwin(_Case):
    def test_no_pair_folder_stops_without_drafts(self):
        folder = self.root / "P907"
        folder.mkdir()
        cv2.imwrite(str(folder / "20250106151500000.png"), make_base(seed=7))
        cv2.imwrite(str(folder / "20250106161500000.png"), make_base(seed=8))  # 1 小时后
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["status"], "no_twin")
        self.assertEqual(r["pairs"], [])
        self.assertEqual(r["four_marks_drafts"] + r["two_marks_pending"], [])
        self.assertEqual(sorted(r["no_twin"]),
                         sorted(["20250106151500000.png", "20250106161500000.png"]))
        self.assertEqual(list(folder.rglob("*.json")), [])   # 不产任何草稿
        self.assertEqual(list(folder.rglob("_predictions")), [])


class TestSegment(_Case):
    def test_segment_produces_stub_json(self):
        folder = write_twin_folder(self.root / "P908", CROSS4)
        r = folder_pipeline.run_folder(folder, self.out, segment=True, label="mass")
        self.assertEqual(r["status"], "completed")
        draft = r["four_marks_drafts"][0]
        self.assertTrue(draft["segmented"])
        doc = json.loads(Path(draft["json_path"]).read_text(encoding="utf-8"))
        self.assertEqual([s["label"] for s in doc["shapes"]], ["mass"])
        self.assertEqual(labelme_io.validate_labelme(doc), [])
        self.assertEqual(doc["imagePath"], CLEAN)        # 分割在无十字孪生帧上
        self.assertTrue((folder / "_ai_original" / Path(CLEAN).with_suffix(".json")).exists())

    def test_segment_requires_label(self):
        folder = write_twin_folder(self.root / "P909", CROSS4)
        with self.assertRaisesRegex(ValueError, "label"):
            folder_pipeline.run_folder(folder, self.out, segment=True)

    def test_preannotate_require_reference_compat(self):
        # 无 PDF/无 ref 的输入文件夹：默认行为不变（向后兼容）
        folder = write_twin_folder(self.root / "P910", [])
        img = folder / CLEAN
        with self.assertRaises(annotate.NoReferenceError):
            annotate.preannotate(folder, [{"label": "mass", "box": [100, 100, 200, 200]}],
                                 image=img)
        # require_reference=False + 显式 image → 跳过参照门禁（folder_pipeline 场景）
        r = annotate.preannotate(folder, [{"label": "mass", "box": [100, 100, 200, 200]}],
                                 image=img, require_reference=False)
        self.assertEqual(r["status"], "saved")
        self.assertEqual(labelme_io.validate_labelme(
            json.loads(Path(r["json_path"]).read_text(encoding="utf-8"))), [])


class TestRunFoldersAndCLI(_Case):
    def test_run_folders_isolates_failures(self):
        good = write_twin_folder(self.root / "good", CROSS4)
        r = folder_pipeline.run_folders([good, self.root / "missing"],
                                        self.out, segment=False, label=None)
        self.assertEqual(len(r["folders"]), 1)
        self.assertEqual(r["folders"][0]["folder_id"], "good")
        self.assertEqual(len(r["failed"]), 1)
        self.assertIn("missing", r["failed"][0]["error"])
        total = json.loads(Path(r["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(len(total["failed"]), 1)

    def test_cli_folder_pipeline_segment(self):
        folder = write_twin_folder(self.root / "P911", CROSS4)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv",
                               ["us-copilot", "folder-pipeline", str(folder),
                                "--segment", "--label", "mass", "--out", str(self.out)]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = 0
            try:
                cli.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 1
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("completed", out.getvalue())
        self.assertTrue((folder / CLEAN).with_suffix(".json").exists())

    def test_cli_segment_without_label_errors(self):
        folder = write_twin_folder(self.root / "P912", CROSS4)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv",
                               ["us-copilot", "folder-pipeline", str(folder),
                                "--segment", "--out", str(self.out)]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                cli.main()
        self.assertIn("--label", str(cm.exception.code))

    def test_cli_report_only_by_default(self):
        folder = write_twin_folder(self.root / "P913", CROSS2)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv",
                               ["us-copilot", "folder-pipeline", str(folder),
                                "--out", str(self.out)]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = 0
            try:
                cli.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 1
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("two_marks_pending", out.getvalue())
        self.assertEqual(list(folder.glob("*.json")), [])   # 默认只产报告与候选


class TestTwinMatchingUnits(_Case):
    def test_parse_timestamp(self):
        self.assertAlmostEqual(twin_matching.parse_timestamp(CLEAN),
                               twin_matching.parse_timestamp(MEASURED) - 10.161, places=2)
        self.assertIsNone(twin_matching.parse_timestamp("pdf_ab12cd34ef56_0017.jpg"))
        self.assertAlmostEqual(
            abs(twin_matching.parse_timestamp("20250106151500000.png")
                - twin_matching.parse_timestamp("20250106161500000.png")), 3600.0, places=2)

    def test_sparse_diff_stats(self):
        a = np.full((100, 100), 60, np.uint8)
        b = a.copy()
        b[40:44, 40:44] = 200
        s = twin_matching.sparse_diff_stats(a, b)
        self.assertEqual((s["median"], s["p90"]), (0.0, 0.0))
        self.assertGreater(s["frac_gt12"], 0)
        with self.assertRaises(ValueError):
            twin_matching.sparse_diff_stats(a, np.zeros((50, 50), np.uint8))

    def test_pdf_copy_duplicate_caught_without_timestamp(self):
        # PDF 嵌入件副本无时间戳：同尺寸全配也要识别为 duplicate，不进孪生
        folder = self.root / "P914"
        folder.mkdir()
        base = make_base()
        cv2.imwrite(str(folder / CLEAN), base)
        cv2.imwrite(str(folder / "pdf_ab12cd34ef56_0017.png"), base.copy())
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual([p["status"] for p in r["pairs"]], ["duplicate"])
        self.assertIsNone(r["pairs"][0]["measured"])
        self.assertEqual(r["status"], "no_twin")

    def test_ambiguous_one_to_many(self):
        # clean 同图副本（Δt=5s）+ 唯一 measured：一对多 → ambiguous，不自动通过
        folder = self.root / "P915"
        folder.mkdir()
        base = make_base()
        measured = base.copy()
        for cx, cy in CROSS4:
            draw_cross(measured, cx, cy)
        cv2.imwrite(str(folder / "20250106151900133.png"), base)      # clean
        cv2.imwrite(str(folder / "20250106151905133.png"), base.copy())  # 同图副本
        cv2.imwrite(str(folder / MEASURED), measured)
        r = folder_pipeline.run_folder(folder, self.out)
        pair_statuses = {p["status"] for p in r["pairs"]}
        self.assertIn("duplicate", pair_statuses)
        self.assertIn("ambiguous", pair_statuses)
        self.assertNotIn("paired", pair_statuses)          # 禁止取最高分自动通过
        self.assertEqual(r["status"], "needs_review")


if __name__ == "__main__":
    unittest.main()
