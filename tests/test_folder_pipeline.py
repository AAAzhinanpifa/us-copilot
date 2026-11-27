"""文件夹级一键标注流水线回归测试（twin_matching + folder_pipeline + CLI + preannotate 兼容）。

全部用 tmp_path 合成图（cv2 画灰底噪声+亮椭圆），禁用临床数据目录当固件。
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


def draw_cross(img, cx, cy, r=10, broken=False, color=(255, 255, 255), thickness=2):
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


def draw_cyan_ui(img):
    """铺满画面的青色细线/刻度（界面元素）：彩色像素远超 0.4%，但全是细笔画。"""
    for y in range(80, 400, 24):
        cv2.line(img, (90, y), (550, y), (230, 230, 40), 2)


def draw_blue_flow(img, cx=400, cy=300, radius=30):
    """蓝色血流斑块（紧实大块，B-R>15、暖色占比 0）。"""
    cv2.circle(img, (cx, cy), radius, (230, 80, 30), -1)


class TestCoolUiScreen(_Case):
    def test_thin_cyan_ui_strokes_do_not_trigger_review(self):
        img = make_base()
        draw_cyan_ui(img)
        s = twin_matching.color_screen(img)
        self.assertEqual(s["status"], "pass")
        self.assertGreater(s["n_cool_ui_px"], 0)
        self.assertLess(s["color_frac"], twin_matching.COLOR_FRAC_REVIEW)

    def test_compact_blue_blob_still_needs_review(self):
        img = make_base()
        draw_blue_flow(img)
        s = twin_matching.color_screen(img)
        self.assertEqual(s["status"], "needs_review")      # 蓝色血流不能被当界面放行
        self.assertEqual(s["warm_frac"], 0.0)

    def test_cyan_cross_and_text_overlay_pass_in_pipeline(self):
        folder = self.root / "P920"
        folder.mkdir()
        img = make_base()
        draw_cyan_ui(img)
        cv2.imwrite(str(folder / CLEAN), img)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["color_review"], [])
        self.assertEqual(r["n_needs_review"], 0)


class TestFolderStatusSemantics(_Case):
    def test_stray_color_review_does_not_mask_no_twin(self):
        folder = self.root / "P921"
        folder.mkdir()
        flow = make_base(seed=7)
        draw_blue_flow(flow)
        cv2.imwrite(str(folder / "20250106151500000.png"), flow)
        cv2.imwrite(str(folder / "20250106161500000.png"), make_base(seed=8))
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["status"], "no_twin")           # 不被单张彩色复核盖住
        self.assertEqual(r["n_needs_review"], 1)
        self.assertEqual(r["needs_review"][0]["reasons"], ["entry_color_needs_review"])

    def test_stray_color_review_does_not_mask_drafts(self):
        folder = write_twin_folder(self.root / "P922", CROSS4)
        flow = make_base(seed=9)
        draw_blue_flow(flow)
        cv2.imwrite(str(folder / "20250106161500000.png"), flow)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["status"], "completed")
        self.assertEqual(len(r["four_marks_drafts"]), 1)
        self.assertEqual(r["n_needs_review"], 1)

    def test_ambiguous_pair_alone_is_needs_review(self):
        # 只有待复核配对、没有草稿 → needs_review（不是 no_twin）
        folder = self.root / "P923"
        folder.mkdir()
        base = make_base()
        measured = base.copy()
        for cx, cy in CROSS4:
            draw_cross(measured, cx, cy)
        cv2.imwrite(str(folder / "20250106151900133.png"), base)
        cv2.imwrite(str(folder / "20250106151905133.png"), _slightly_different(base))
        cv2.imwrite(str(folder / MEASURED), measured)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["status"], "needs_review")
        self.assertGreaterEqual(r["n_needs_review"], 1)

    def test_segment_requested_but_failed_is_not_completed(self):
        folder = write_twin_folder(self.root / "P924", CROSS4)
        folder_pipeline.run_folder(folder, self.out / "1", segment=True, label="mass", allow_external_write=True)
        js = (folder / CLEAN).with_suffix(".json")
        before = js.read_bytes()
        r = folder_pipeline.run_folder(folder, self.out / "2", segment=True, label="mass",
                                       allow_external_write=True)
        self.assertEqual(js.read_bytes(), before)           # 已有 JSON（可能含人工修正）不覆盖
        self.assertEqual(r["four_marks_drafts"][0]["skipped"], "already_annotated")
        self.assertEqual(r["n_needs_review"], 0)            # 重跑不是分割失败
        self.assertEqual(r["status"], "completed")

    def test_real_segmentation_failure_is_not_completed(self):
        folder = write_twin_folder(self.root / "P927", CROSS4)
        with mock.patch.object(folder_pipeline, "preannotate", side_effect=ValueError("boom")):
            r = folder_pipeline.run_folder(folder, self.out, segment=True, label="mass",
                                           allow_external_write=True)
        self.assertEqual(r["status"], "needs_review")
        self.assertIn("segmentation_failed:boom", r["needs_review"][0]["reasons"][0])

    def test_segment_outside_patients_root_is_refused(self):
        folder = write_twin_folder(self.root / "P928", CROSS4)
        with self.assertRaises(ValueError):
            folder_pipeline.run_folder(folder, self.out, segment=True, label="mass")
        self.assertEqual(list(folder.glob("*.json")), [])


UI_XY = (160, 360)    # 固定位置的界面元素（每个配对里都画在这附近）


def write_two_pairs_with_ui(folder: Path):
    """两个互相隔开 >60s 的孪生配对；每个测量帧在固定位置多一个十字状界面元素。"""
    write_twin_folder(folder, CROSS4 + [UI_XY], seed=7,
                      clean_name="20250106151900133.png",
                      measured_name="20250106151910294.png")
    shifted = [(x - 20, y - 40) for x, y in CROSS4]
    write_twin_folder(folder, shifted + [(UI_XY[0] + 3, UI_XY[1] - 2)], seed=8,
                      clean_name="20250106153000133.png",
                      measured_name="20250106153010294.png")
    return shifted


class TestRepeatedUiMarks(_Case):
    def test_repeated_position_is_filtered_across_pairs(self):
        folder = self.root / "P925"
        shifted = write_two_pairs_with_ui(folder)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual([p["classification"] for p in r["pairs"]], ["four_marks", "four_marks"])
        self.assertEqual(len(r["four_marks_drafts"]), 2)
        self.assertEqual(len(r["ui_repeat_marks"]), 2)     # 每个配对各一个，留痕可查
        boxes = sorted(d["box"] for d in r["four_marks_drafts"])
        self.assertIn(CROSS4_BOX, boxes)
        xs, ys = zip(*shifted)
        self.assertIn([min(xs), min(ys), max(xs), max(ys)], boxes)
        for p in r["pairs"]:
            self.assertEqual(sum(m["kind"] == "ui_repeat" for m in p["marks"]), 1)

    def test_single_pair_cannot_be_judged_so_not_filtered(self):
        folder = write_twin_folder(self.root / "P926", CROSS4 + [UI_XY])
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["ui_repeat_marks"], [])
        self.assertEqual(r["pairs"][0]["classification"], "needs_review")   # 5 个 → 转人工
        self.assertEqual(r["four_marks_drafts"], [])

    def test_flag_repeated_marks_unit(self):
        def mk(*pts, kind="cross"):
            return [{"center": p, "kind": kind} for p in pts]
        a = mk((100, 100), (300, 300)) + mk((50, 50), kind="text")
        b = mk((104, 97), (500, 500))
        c = mk((700, 700))
        flagged = twin_matching.flag_repeated_marks([a, b, c])
        self.assertEqual(len(flagged), 2)                  # a、b 里各一个
        self.assertEqual(a[0]["kind"], "ui_repeat")
        self.assertEqual(b[0]["kind"], "ui_repeat")
        self.assertEqual((a[1]["kind"], b[1]["kind"], c[0]["kind"]), ("cross",) * 3)
        self.assertEqual(a[2]["kind"], "text")             # text 不参与
        self.assertEqual(twin_matching.flag_repeated_marks([a]), [])


class TestClusterAndLetters(_Case):
    def test_cluster_does_not_merge_cross_with_adjacent_letter(self):
        # 十字(11×11) 与紧贴的字母块(间隙 3、外接框会到 29)：不能粘成一个标记
        blocks = [(100, 100, 111, 111, 57), (114, 95, 127, 111, 113)]
        clusters = twin_matching._cluster_blocks(blocks, twin_matching.MARK_CLUSTER_GAP)
        self.assertEqual(len(clusters), 2)
        # 断开的 × 的四个 9×9 小块（外接 ≤ 上限）仍然聚成一个
        pieces = [(100, 100, 109, 109, 40), (112, 100, 121, 109, 40),
                  (100, 112, 109, 121, 40), (112, 112, 121, 121, 40)]
        self.assertEqual(len(twin_matching._cluster_blocks(pieces, twin_matching.MARK_CLUSTER_GAP)), 1)

    def test_adjacent_letter_does_not_bias_center_or_count(self):
        folder = write_twin_folder(self.root / "P930", CROSS4)
        path = folder / MEASURED
        img = cv2.imread(str(path))
        for cx, cy in CROSS4:     # 每个十字右侧紧贴一个更粗更大的字母，亮度低于十字
            cv2.putText(img, "B", (cx + 12, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (170, 170, 170), 2, cv2.LINE_AA)
        cv2.imwrite(str(path), img)
        r = folder_pipeline.run_folder(folder, self.out)
        marks = r["pairs"][0]["marks"]
        crosses = [m for m in marks if m["kind"] == "cross"]
        self.assertEqual(len(crosses), 4, [(m["kind"], m["center"]) for m in marks])
        for cx, cy in CROSS4:     # 中心没有被字母拉偏
            self.assertLessEqual(min(np.hypot(m["center"][0] - cx, m["center"][1] - cy)
                                     for m in crosses), 3)
        self.assertEqual(r["four_marks_drafts"][0]["box"], CROSS4_BOX)

    def test_oversized_broken_cross_fails_safe_to_review(self):
        # 外接框超过上限的断开 ×（半径 16）会被拆成碎块：已知局限，方向必须是转人工而不是错框
        folder = write_twin_folder(self.root / "P931", CROSS4, broken=True)
        path = folder / MEASURED
        img = cv2.imread(str(self.root / "P931" / CLEAN))
        for cx, cy in CROSS4:
            draw_cross(img, cx, cy, r=16, broken=True)
        cv2.imwrite(str(path), img)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["four_marks_drafts"], [])
        self.assertNotEqual(r["pairs"][0]["classification"], "four_marks")


def _slightly_different(base):
    """与 base 差一小块亮斑：差异稀疏（仍可配对）但不是逐像素相同。"""
    img = base.copy()
    img[300:306, 300:306] = 255
    return img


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
        r2 = folder_pipeline.run_folder(folder2, self.out / "b", segment=True, label="mass", allow_external_write=True)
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
        r = folder_pipeline.run_folder(folder, self.out, segment=True, label="mass", allow_external_write=True)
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
        self.assertTrue(r["folders"][0]["folder_id"].startswith("folder-"))   # 非脱敏编号目录名不进 id
        self.assertNotIn("good", r["folders"][0]["folder_id"])
        self.assertTrue((self.out / r["folders"][0]["folder_id"] / "report.json").exists())
        self.assertEqual(len(r["failed"]), 1)
        self.assertIn("missing", r["failed"][0]["error"])
        total = json.loads(Path(r["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(len(total["failed"]), 1)

    def test_cli_folder_pipeline_segment(self):
        folder = write_twin_folder(self.root / "P911", CROSS4)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv",
                               ["us-copilot", "folder-pipeline", str(folder),
                                "--segment", "--label", "mass", "--allow-external-write",
                                "--out", str(self.out)]), \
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
        # 两张略有差异（非逐像素相同）的 clean + 唯一 measured：一对多 → ambiguous，不自动通过
        folder = self.root / "P915"
        folder.mkdir()
        base = make_base()
        measured = base.copy()
        for cx, cy in CROSS4:
            draw_cross(measured, cx, cy)
        cv2.imwrite(str(folder / "20250106151900133.png"), base)      # clean
        cv2.imwrite(str(folder / "20250106151905133.png"), _slightly_different(base))
        cv2.imwrite(str(folder / MEASURED), measured)
        r = folder_pipeline.run_folder(folder, self.out)
        pair_statuses = {p["status"] for p in r["pairs"]}
        self.assertIn("ambiguous", pair_statuses)
        self.assertNotIn("paired", pair_statuses)          # 禁止取最高分自动通过
        self.assertEqual(r["status"], "needs_review")

    def test_exact_duplicate_of_clean_is_folded_so_pair_survives(self):
        # P004 实际情形：clean 有逐像素相同的副本。折叠后真孪生不再被拖成一对多
        folder = self.root / "P916"
        folder.mkdir()
        base = make_base()
        measured = base.copy()
        for cx, cy in CROSS4:
            draw_cross(measured, cx, cy)
        cv2.imwrite(str(folder / "20250106151900133.png"), base)
        cv2.imwrite(str(folder / "20250106151905133.png"), base.copy())
        cv2.imwrite(str(folder / MEASURED), measured)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["status"], "completed")
        self.assertEqual(len(r["four_marks_drafts"]), 1)
        self.assertEqual(len(r["duplicates_folded"]), 1)
        self.assertEqual(r["duplicates_folded"][0]["kept"], "20250106151900133.png")
        self.assertEqual(r["duplicates_folded"][0]["dropped"], ["20250106151905133.png"])
        self.assertIn("duplicate", {p["status"] for p in r["pairs"]})   # 副本留痕
        self.assertEqual(r["no_twin"], [])


class TestReviewFollowups(_Case):
    """评审遗留项：差一点的配对留痕、时间/差分方向冲突、unknown 阻止出框、分组校验、脱敏 id。"""

    def test_near_miss_pair_is_reported_not_paired(self):
        folder = self.root / "P940"
        folder.mkdir()
        base = make_base()
        measured = base.copy()
        measured[150:210, 100:160] = 255            # ~3600 像素的大块叠加物：占比 1%~2%
        cv2.imwrite(str(folder / CLEAN), base)
        cv2.imwrite(str(folder / MEASURED), measured)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual([p for p in r["pairs"] if p["status"] == "paired"], [])
        self.assertEqual(len(r["rejected_pairs"]), 1)
        rj = r["rejected_pairs"][0]
        self.assertEqual(rj["reason"], "not_sparse_enough")
        self.assertGreaterEqual(rj["frac_gt12"], twin_matching.SPARSE_FRAC_MAX)
        self.assertLess(rj["frac_gt12"], twin_matching.NEAR_MISS_FRAC_MAX)
        self.assertEqual(r["status"], "no_twin")      # 只留痕，绝不自动放行

    def test_timestamp_vs_diff_direction_conflict_goes_to_review(self):
        # 带十字的帧文件名时间反而更早：时间戳说它是 clean，差分说它带叠加物
        folder = write_twin_folder(self.root / "P941", CROSS4,
                                   measured_name="20250106151900000.png",
                                   clean_name="20250106151910000.png")
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertTrue(r["pairs"][0]["order_conflict"])
        self.assertEqual(r["four_marks_drafts"], [])
        self.assertEqual(r["pairs"][0]["classification"], "needs_review")
        self.assertIn("order_conflict_timestamp_vs_cross", r["needs_review"][0]["reasons"])

    def test_normal_order_has_no_conflict(self):
        folder = write_twin_folder(self.root / "P942", CROSS4)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertFalse(r["pairs"][0]["order_conflict"])

    def test_unknown_marks_block_two_marks(self):
        # 两个端点之外还有 3 个紧挨的十字候选（无法判断）→ 个数不可信，不能进 two_marks_pending
        folder = write_twin_folder(self.root / "P943",
                                   CROSS2 + [(300, 120), (315, 120), (330, 120)])
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["two_marks_pending"], [])
        self.assertEqual(r["pairs"][0]["classification"], "needs_review")
        self.assertTrue(any(x.startswith("unknown_marks_present")
                            for n in r["needs_review"] for x in n["reasons"]))

    def test_tiny_unknown_specks_do_not_block(self):
        # 真实数据里 unknown 多是面积 6–9 的文字碎屑（P005），不能拖垮整对
        folder = write_twin_folder(self.root / "P947", CROSS4)
        real = twin_matching.diff_marks

        def with_speck(a, b, roi):
            return real(a, b, roi) + [{"kind": "unknown", "center": [190, 600], "area": 8,
                                       "symmetry": 1.0, "bbox": None}]
        with mock.patch.object(twin_matching, "diff_marks", side_effect=with_speck):
            r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(len(r["four_marks_drafts"]), 1)

    def test_no_timestamp_pair_side_decided_by_cross_evidence_not_brightness(self):
        # 无时间戳的对：亮度初判不可靠（叠加物可比背景暗），按十字臂对比度改判
        folder = write_twin_folder(self.root / "P948", CROSS4,
                                   measured_name="pdf_aa_0001_measured.png",
                                   clean_name="pdf_aa_0002_clean.png")
        wrong = (folder / "pdf_aa_0002_clean.png", folder / "pdf_aa_0001_measured.png")
        real = twin_matching._order_pair
        with mock.patch.object(twin_matching, "_order_pair",
                               side_effect=lambda *a, **k: (wrong, "diff_brightness")):
            r = folder_pipeline.run_folder(folder, self.out)
        e = r["pairs"][0]
        self.assertTrue(e["side_strength"].get("swapped"))
        self.assertTrue(e["measured"].endswith("pdf_aa_0001_measured.png"))
        self.assertTrue(e["clean_twin"].endswith("pdf_aa_0002_clean.png"))
        self.assertEqual(len(r["four_marks_drafts"]), 1)
        self.assertTrue(r["four_marks_drafts"][0]["measured"].endswith("measured.png"))

    def test_crossing_lines_pairing(self):
        # 真实测量径端点不成矩形，但两条径相交：应认
        self.assertTrue(twin_matching.crossing_lines_pairing(
            [(586, 290), (488, 313), (616, 372), (544, 380)])["ok"])
        self.assertTrue(twin_matching.crossing_lines_pairing(CROSS4)["ok"])
        # 四点共线 / 一个远点：不认
        self.assertFalse(twin_matching.crossing_lines_pairing(
            [(100, 100), (200, 100), (300, 100), (400, 100)])["ok"])
        self.assertFalse(twin_matching.crossing_lines_pairing(
            [(200, 200), (300, 200), (250, 300), (600, 120)])["ok"])

    def test_four_marks_not_forming_a_group_not_boxed(self):
        # 四个互异点但不成矩形/平行四边形（如混入界面点）：不出框
        pts = [(200, 200), (300, 200), (250, 300), (600, 120)]
        folder = write_twin_folder(self.root / "P944", pts)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertEqual(r["four_marks_drafts"], [])
        self.assertEqual(r["pairs"][0]["classification"], "needs_review")
        self.assertTrue(any(x.startswith("four_marks_not_a_group")
                            for n in r["needs_review"] for x in n["reasons"]))

    def test_good_four_marks_record_grouping(self):
        folder = write_twin_folder(self.root / "P945", CROSS4)
        r = folder_pipeline.run_folder(folder, self.out)
        self.assertTrue(r["pairs"][0]["grouping"]["unique"])

    def test_folder_alias_hides_non_deidentified_names(self):
        self.assertEqual(folder_pipeline.folder_alias(self.root / "P004"), "P004")
        a = folder_pipeline.folder_alias(self.root / "张三_20250101")
        self.assertTrue(a.startswith("folder-"))
        self.assertNotIn("张", a)
        self.assertEqual(a, folder_pipeline.folder_alias(self.root / "张三_20250101"))
        folder = write_twin_folder(self.root / "李四_13579", CROSS4)
        r = folder_pipeline.run_folder(folder, self.out / "x")
        self.assertNotIn("李四", r["folder_id"])
        self.assertIn("李四", r["source_dir"])      # 真实路径只留在报告字段里（本机、gitignore）

    def test_find_twin_pairs_reuses_given_rois_and_images(self):
        folder = write_twin_folder(self.root / "P946", CROSS4)
        paths = sorted(folder.glob("*.png"))
        imgs = {p: cv2.imread(str(p)) for p in paths}
        rois = {p: [0, 0, W, H] for p in paths}
        with mock.patch.object(twin_matching, "suggest_roi", side_effect=AssertionError("不该重算")), \
                mock.patch.object(twin_matching.cv2, "imread", side_effect=AssertionError("不该重读")):
            pairs = twin_matching.find_twin_pairs(paths, imgs=imgs, rois=rois)
        self.assertEqual([p["status"] for p in pairs], ["paired"])

    def test_cli_rejects_stray_positional_args(self):
        err = io.StringIO()
        with mock.patch.object(sys, "argv", ["us-copilot", "qc", "P001", "oops"]), \
                contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                cli.main()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("oops", err.getvalue())


if __name__ == "__main__":
    unittest.main()
