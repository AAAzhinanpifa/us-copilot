"""无医生提示图候选的机器直分 + 最终统一审查测试（pipeline_review core + 本机 HTTP 页）。

全部 tmp_path 合成图（cv2 灰底+亮椭圆），禁用临床数据目录。
规则（2026-11-24 用户定稿口径）：机器定位器出框后**直接**分割草稿（不逐张确认机器框），
人只在最后统一审查：accept / edit_box / no_lesion / skip_unannotatable / retry。
未终审草稿（needs_final_review / human_edit_requested）不算人工完成；
no_lesion 绝不当 accepted；已有 JSON/人工修正不被覆盖。

用法：python -m pytest tests/test_unprompted_review.py -q
"""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

from test_folder_pipeline import make_base  # noqa: E402

import pipeline_review as page  # noqa: E402
from us_copilot_core import pipeline_review  # noqa: E402

BOX = [200, 150, 450, 330]
EDITED = [210, 160, 440, 320]
IMG_NAME = "20250106151500000.png"      # 无提示图（no_twin 队列）
IMG2 = "20250106151505000.png"


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.reports = self.root / "reports"
        self._env = mock.patch.dict(os.environ, {"US_BACKEND": "stub"})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def make_report(self, name="P960"):
        """合成 no_twin 报告 + 源目录两张图（无孪生配对）。"""
        d = self.root / name
        d.mkdir(parents=True)
        cv2.imwrite(str(d / IMG_NAME), make_base())
        cv2.imwrite(str(d / IMG2), make_base(seed=9))
        rp_dir = self.reports / name
        rp_dir.mkdir(parents=True, exist_ok=True)
        report = {"folder_id": name, "source_dir": str(d), "status": "no_twin", "n_input": 2,
                  "excluded_color": [], "color_review": [],
                  "roi": [{"image": IMG_NAME, "roi": [40, 40, 600, 440], "method": "texture-component-v1"},
                          {"image": IMG2, "roi": [40, 40, 600, 440],
                           "method": "texture-component-v1"}],
                  "pairs": [], "two_marks_pending": [], "four_marks_drafts": [],
                  "no_twin": [IMG_NAME, IMG2], "needs_review": []}
        rp = rp_dir / "report.json"
        rp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        return d, report, rp

    def write_candidates(self, name="P960", items=None, detector=None):
        cdir = self.reports / "candidates"
        cdir.mkdir(parents=True, exist_ok=True)
        doc = {"candidates": items if items is not None else
               [{"id": "c1", "image": IMG_NAME, "box": BOX, "score": 0.87}],
               "detector": detector if detector is not None else
               {"model": "resunet-test", "dataset": "stub", "threshold": 0.5}}
        cp = cdir / f"{name}.json"
        cp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        return cp

    def read(self, rp):
        return json.loads(Path(rp).read_text(encoding="utf-8"))

    def cand(self, rp, cid="c1"):
        return next(c for c in self.read(rp)["unprompted_candidates"] if c["id"] == cid)


class TestAddCandidates(_Case):
    def test_inject_default_path_and_whitelist(self):
        d, _, rp = self.make_report()
        self.write_candidates()
        r = pipeline_review.add_detector_candidates(rp)          # 默认 candidates/<dir>.json
        self.assertEqual((r["n_added"], r["n_candidates"]), (1, 1))
        cand = self.cand(rp)
        self.assertEqual((cand["id"], cand["source"], cand["state"]),
                         ("c1", "machine_box", "machine_candidate"))
        self.assertEqual(cand["box"], BOX)
        self.assertEqual(self.read(rp)["detector"]["model"], "resunet-test")
        self.assertFalse((d / IMG_NAME).with_suffix(".json").exists())   # 注入本身不分割
        # 白名单：任意路径/不在报告里的图/越界框都拒绝
        for bad in ("/etc/passwd", "../outside.png", "not_listed.png"):
            with self.assertRaises(ValueError, msg=bad):
                pipeline_review.add_detector_candidates(
                    rp, self.write_candidates(items=[{"id": "bad", "image": bad, "box": BOX, "score": 1}]))
        with self.assertRaises(ValueError):
            pipeline_review.add_detector_candidates(
                rp, self.write_candidates(items=[{"id": "bad", "image": IMG_NAME,
                                                  "box": [0, 0, 9999, 100], "score": 1}]))
        # 无候选文件：FileNotFoundError（页面据此提示"尚未生成机器候选"）
        with self.assertRaises(FileNotFoundError):
            pipeline_review.add_detector_candidates(rp, self.root / "nope.json")

    def test_explicit_path_and_mask_kept_for_final_review(self):
        _, _, rp = self.make_report("P961")
        cp = self.root / "custom.json"
        cp.write_text(json.dumps([{"id": "m1", "image": IMG_NAME, "box": BOX, "score": 0.5,
                                   "candidate_mask_path": "/tmp/x.png"}]), encoding="utf-8")
        pipeline_review.add_detector_candidates(rp, cp)
        self.assertEqual(self.cand(rp, "m1")["candidate_mask_path"], "/tmp/x.png")

    def test_reinjection_never_overrides_human_or_segmented(self):
        _, _, rp = self.make_report("P962")
        self.write_candidates("P962")
        pipeline_review.add_detector_candidates(rp)
        pipeline_review.segment_unprompted(rp, "mass", allow_external_write=True)
        pipeline_review.review_unprompted(rp, "c1", "accept", confirmed=True, reviewer="星宇")
        # 重复注入（机器框变了）：accepted 状态/几何/分割结果保留，机器字段可更新
        self.write_candidates("P962", items=[{"id": "c1", "image": IMG_NAME,
                                              "box": [220, 170, 460, 340], "score": 0.93}])
        r = pipeline_review.add_detector_candidates(rp)
        self.assertEqual(r["n_human_decisions_kept"], 1)
        cand = self.cand(rp)
        self.assertEqual(cand["state"], "human_accepted")
        self.assertEqual(cand["machine_box"]["box"], BOX)          # 接受的机器框不被覆盖
        self.assertEqual(cand["box"], [220, 170, 460, 340])        # 机器字段更新
        self.assertEqual(cand["score"], 0.93)
        self.assertEqual(cand["reviewer"], "星宇")


class TestSegmentUnprompted(_Case):
    def setUp(self):
        super().setUp()
        self.d, _, self.rp = self.make_report("P965")
        self.write_candidates("P965", items=[
            {"id": "c1", "image": IMG_NAME, "box": BOX, "score": 0.9},
            {"id": "c2", "image": IMG2, "box": [100, 100, 260, 260], "score": 0.8}])
        pipeline_review.add_detector_candidates(self.rp)

    def test_machine_box_direct_segmentation_without_human_confirmation(self):
        s = pipeline_review.segment_unprompted(self.rp, "mass", allow_external_write=True)
        self.assertEqual((s["n_attempted"], s["n_segmented"], s["n_failed"]), (2, 2, 0))
        for cid in ("c1", "c2"):
            cand = self.cand(self.rp, cid)
            self.assertEqual(cand["state"], "needs_final_review")   # 机器草稿待终审
            self.assertEqual(cand["source"], "machine_box")
            self.assertTrue(cand["segmented"])
            self.assertEqual(cand["segment_result"]["backend"], "stub")
        js = (self.d / IMG_NAME).with_suffix(".json")
        self.assertTrue(js.exists())
        doc = json.loads(js.read_text())
        self.assertEqual(doc["imagePath"], IMG_NAME)                # 写在原始无提示图上
        self.assertEqual([sh["label"] for sh in doc["shapes"]], ["mass"])
        # 未终审 ≠ 人工完成
        self.assertEqual(s["unprompted_summary"]["queue_status"], "needs_final_review")
        self.assertEqual(s["unprompted_summary"]["by_state"]["needs_final_review"], 2)
        # 幂等：重跑不再 attempt、不覆盖
        before = js.read_bytes()
        s2 = pipeline_review.segment_unprompted(self.rp, "mass", allow_external_write=True)
        self.assertEqual(s2["n_attempted"], 0)
        self.assertEqual(js.read_bytes(), before)

    def test_existing_json_skipped_not_overwritten(self):
        js = (self.d / IMG_NAME).with_suffix(".json")
        js.write_text('{"human": "edit"}', encoding="utf-8")        # 已有人工修正
        s = pipeline_review.segment_unprompted(self.rp, "mass", allow_external_write=True)
        self.assertEqual((s["n_skipped_existing"], s["n_segmented"]), (1, 1))
        self.assertEqual(js.read_text(encoding="utf-8"), '{"human": "edit"}')
        cand = self.cand(self.rp, "c1")
        self.assertEqual(cand["skipped"], "already_annotated")
        self.assertEqual(cand["state"], "needs_final_review")       # 人工修正存在 → 仍待人终审

    def test_write_protection_and_label_required(self):
        with self.assertRaises(ValueError):
            pipeline_review.segment_unprompted(self.rp, "", allow_external_write=True)
        with self.assertRaises(ValueError):                         # tmp 目录不在 data/patients/
            pipeline_review.segment_unprompted(self.rp, "mass")
        self.assertEqual(list(self.d.glob("*.json")), [])

    def test_list_counts_split_final_review_and_accepted(self):
        pipeline_review.segment_unprompted(self.rp, "mass", allow_external_write=True)
        pipeline_review.review_unprompted(self.rp, "c1", "accept", confirmed=True)
        f = next(x for x in pipeline_review.list_folder_reports(self.reports) if x["dir"] == "P965")
        self.assertEqual(f["n_unprompted_candidates"], 2)
        self.assertEqual(f["n_unprompted_needs_final_review"], 1)   # needs_final_review 与 accepted 分开
        self.assertEqual(f["n_unprompted_accepted"], 1)
        self.assertEqual(f["status"], "no_twin")                    # 文件夹原状态保留


class TestFinalReview(_Case):
    def setUp(self):
        super().setUp()
        self.d, _, self.rp = self.make_report("P963")
        self.write_candidates("P963")
        pipeline_review.add_detector_candidates(self.rp)

    def test_unconfirmed_or_unknown_rejected(self):
        for kwargs in ({"action": "accept", "confirmed": False},
                       {"action": "accept", "confirmed": "yes"},
                       {"action": "auto", "confirmed": True}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                pipeline_review.review_unprompted(self.rp, "c1", **kwargs)
        with self.assertRaises(ValueError):
            pipeline_review.review_unprompted(self.rp, "nope", "accept", confirmed=True)

    def test_accept_after_segmentation_keeps_geometry_and_traces(self):
        pipeline_review.segment_unprompted(self.rp, "mass", allow_external_write=True)
        js = (self.d / IMG_NAME).with_suffix(".json")
        before = js.read_bytes()
        r = pipeline_review.review_unprompted(self.rp, "c1", "accept", confirmed=True,
                                              reviewer="星宇")
        self.assertEqual(r["state"], "human_accepted")
        cand = self.cand(self.rp)
        self.assertEqual(cand["reviewer"], "星宇")
        self.assertTrue(cand["reviewed_at"])
        self.assertEqual(cand["machine_box"]["box"], BOX)           # 不动几何
        self.assertEqual(cand["box"], BOX)
        self.assertEqual(js.read_bytes(), before)
        self.assertEqual(r["unprompted_summary"]["queue_status"], "human_reviewed")
        self.assertEqual(cand["history"][-1]["action"], "accept")

    def test_no_lesion_never_accepted_and_json_not_deleted(self):
        pipeline_review.segment_unprompted(self.rp, "mass", allow_external_write=True)
        js = (self.d / IMG_NAME).with_suffix(".json")
        r = pipeline_review.review_unprompted(self.rp, "c1", "no_lesion", confirmed=True,
                                              reviewer="星宇")
        self.assertEqual(r["state"], "no_lesion")
        cand = self.cand(self.rp)
        self.assertNotEqual(cand["state"], "human_accepted")        # 否定≠接受
        self.assertEqual(cand["history"][-1]["action"], "no_lesion")
        self.assertTrue(js.exists())                                # JSON 不删除，仅记状态
        # 队列：显式否定算人处理过，但不是 accepted
        self.assertEqual(r["unprompted_summary"]["by_state"].get("human_accepted", 0), 0)
        self.assertEqual(r["unprompted_summary"]["queue_status"], "human_reviewed")
        # 终态不能直接改判为可标；只能 retry
        for act in ("accept", "edit_box", "confirm_box"):
            with self.assertRaises(ValueError, msg=act):
                pipeline_review.review_unprompted(self.rp, "c1", act, box=EDITED, confirmed=True)

    def test_edit_box_keeps_history_and_does_not_overwrite(self):
        pipeline_review.segment_unprompted(self.rp, "mass", allow_external_write=True)
        js = (self.d / IMG_NAME).with_suffix(".json")
        before = js.read_bytes()
        r = pipeline_review.review_unprompted(self.rp, "c1", "edit_box", box=EDITED,
                                              confirmed=True, reviewer="星宇")
        self.assertEqual(r["state"], "human_edit_requested")
        cand = self.cand(self.rp)
        self.assertEqual(cand["human_box"]["box"], EDITED)
        self.assertEqual(cand["human_box"]["source"], "human_box")
        self.assertEqual(cand["machine_box"]["box"], BOX)           # 旧机器框保留
        self.assertEqual(cand["source"], "machine_box")
        self.assertEqual(js.read_bytes(), before)                   # 不自动覆盖已有 JSON/人工改动
        self.assertEqual(r["unprompted_summary"]["queue_status"], "needs_final_review")
        # 非法编辑框拒绝
        with self.assertRaises(ValueError):
            pipeline_review.review_unprompted(self.rp, "c1", "edit_box", box=[0, 0, 5, 5],
                                              confirmed=True)

    def test_retry_returns_to_machine_candidate(self):
        pipeline_review.review_unprompted(self.rp, "c1", "no_lesion", confirmed=True)
        r = pipeline_review.review_unprompted(self.rp, "c1", "retry", confirmed=True)
        self.assertEqual(r["state"], "machine_candidate")
        self.assertEqual(r["unprompted_summary"]["queue_status"], "needs_segment")
        self.assertEqual(len(self.cand(self.rp)["history"]), 2)     # 旧人工决定不丢
        # retry 后可重新分割（幂等保护仍在）
        s = pipeline_review.segment_unprompted(self.rp, "mass", allow_external_write=True)
        self.assertEqual(s["n_attempted"], 1)
        self.assertEqual(self.cand(self.rp)["state"], "needs_final_review")

    def test_confirm_box_legacy_kept_but_not_required(self):
        # 旧 confirm_box 仍可用作可选人工退回工具，但默认不阻塞分割
        r = pipeline_review.review_unprompted(self.rp, "c1", "confirm_box", confirmed=True)
        self.assertEqual(r["state"], "human_box_ready")
        self.assertEqual(r["human_box"]["source"], "human_box")


class TestUnpromptedImageWhitelist(_Case):
    def setUp(self):
        super().setUp()
        _, _, self.rp = self.make_report("P964")
        self.write_candidates("P964")
        pipeline_review.add_detector_candidates(self.rp)
        self.report = self.read(self.rp)

    def test_returns_original_unmarked_image(self):
        p = pipeline_review.unprompted_image(self.report, "c1")
        self.assertEqual(Path(p).name, IMG_NAME)                  # 原始无十字图，不是替代图
        for bad in ("nope", "../../etc/passwd", None):
            with self.assertRaises(ValueError, msg=str(bad)):
                pipeline_review.unprompted_image(self.report, bad)
        broken = {"source_dir": self.report["source_dir"], "roi": [], "pairs": [], "no_twin": []}
        with self.assertRaises(ValueError):
            pipeline_review.unprompted_image(broken, "c1")


class TestPageUnprompted(_Case):
    def setUp(self):
        super().setUp()
        self.d, _, self.rp = self.make_report("P966")
        self.server, url = page.make_server(self.reports, 0)
        self.base, _, q = url.partition("/?")
        self.token = q.split("=", 1)[1]
        self.port = self.server.server_port
        self.t = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.t.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        super().tearDown()

    def call(self, path, body=None, token=None, host=None):
        sep = "&" if "?" in path else "?"
        url = f"{self.base}{path}{sep}token={token if token is not None else self.token}"
        headers = {"Host": host or f"127.0.0.1:{self.port}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers.update({"Content-Type": "application/json",
                            "X-Review-Token": token if token is not None else self.token})
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read(), resp.headers.get("Content-Type")
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers.get("Content-Type")

    def test_no_candidates_file_is_not_error(self):
        st, body, _ = self.call("/api/candidates?dir=P966")
        self.assertEqual(st, 200)
        d = json.loads(body)
        self.assertEqual(d["candidates"], [])
        self.assertIn("尚未生成机器候选", d["message"])

    def test_candidate_flow_direct_segment_then_final_review(self):
        self.write_candidates("P966")
        st, body, _ = self.call("/api/candidates?dir=P966")
        self.assertEqual(st, 200)
        d = json.loads(body)
        self.assertEqual(d["candidates"][0]["state"], "machine_candidate")
        self.assertEqual(d["detector"]["model"], "resunet-test")
        # 白名单取图：原始无十字图 PNG；非法 id 拒绝；令牌/Host 门禁
        st, body, ctype = self.call("/api/candidate-image?dir=P966&id=c1")
        self.assertEqual((st, ctype), (200, "image/png"))
        img = cv2.imdecode(np.frombuffer(body, "uint8"), cv2.IMREAD_UNCHANGED)
        self.assertEqual(img.shape, (480, 640, 3))
        for bad in ("nope", "../x", ""):
            self.assertEqual(self.call(f"/api/candidate-image?dir=P966&id={bad}")[0], 400, bad)
        self.assertEqual(self.call("/api/candidate-image?dir=P966&id=c1", token="nope")[0], 403)
        self.assertEqual(self.call("/api/candidates?dir=P966", host="evil:80")[0], 403)
        self.assertEqual(self.call("/api/review-candidate", {"dir": "P966", "id": "c1",
                                                             "action": "accept", "confirmed": True},
                                   token="nope")[0], 403)
        # 主按钮：机器框直接分割草稿（无需逐张确认）
        st, body, _ = self.call("/api/segment-unprompted", {"dir": "P966", "label": "mass",
                                                            "allow_external_write": True})
        d = json.loads(body)
        self.assertEqual(st, 200)
        self.assertEqual(d["n_segmented"], 1)
        self.assertEqual(d["unprompted_summary"]["queue_status"], "needs_final_review")
        js = self.d / IMG_NAME.replace(".png", ".json")
        self.assertTrue(js.exists())
        # 终审可叠加分割轮廓
        st, body, _ = self.call("/api/candidate-contour?dir=P966&id=c1")
        self.assertEqual(st, 200)
        shapes = json.loads(body)["shapes"]
        self.assertEqual(len(shapes), 1)
        self.assertEqual(shapes[0]["label"], "mass")
        # 接受草稿：已分割不阻止 accept，几何不动
        before = js.read_bytes()
        st, body, _ = self.call("/api/review-candidate", {"dir": "P966", "id": "c1",
                                                          "action": "accept", "confirmed": True})
        d = json.loads(body)
        self.assertEqual(d["state"], "human_accepted")
        self.assertEqual(d["unprompted_summary"]["queue_status"], "human_reviewed")
        self.assertEqual(js.read_bytes(), before)
        # 修改框：保留旧机器框，JSON 不被覆盖
        st, body, _ = self.call("/api/review-candidate", {"dir": "P966", "id": "c1",
                                                          "action": "edit_box", "box": EDITED,
                                                          "confirmed": True})
        d = json.loads(body)
        self.assertEqual(d["state"], "human_edit_requested")
        self.assertEqual(d["human_box"]["box"], EDITED)
        self.assertEqual(d["machine_box"]["box"], BOX)
        self.assertEqual(js.read_bytes(), before)
        # 无病灶：显式否定，不能当 accepted；JSON 不删
        st, body, _ = self.call("/api/review-candidate", {"dir": "P966", "id": "c1",
                                                          "action": "no_lesion", "confirmed": True})
        self.assertEqual(json.loads(body)["state"], "no_lesion")
        doc = json.loads(self.rp.read_text())
        cand = doc["unprompted_candidates"][0]
        self.assertNotEqual(cand["state"], "human_accepted")
        self.assertTrue(js.exists())
        self.assertEqual(doc["unprompted_summary"]["by_state"].get("human_accepted", 0), 0)

    def test_segment_unprompted_write_guard_via_http(self):
        self.write_candidates("P966")
        st, body, _ = self.call("/api/segment-unprompted", {"dir": "P966", "label": "mass"})
        self.assertEqual(st, 400)                                 # tmp 目录需显式允许写入
        self.assertEqual(list(self.d.glob("*.json")), [])


class TestMultipleCandidatesSameImage(_Case):
    def test_same_image_candidates_become_two_shapes(self):
        d, _, rp = self.make_report("P968")
        self.write_candidates("P968", items=[
            {"id": "a", "image": IMG_NAME, "box": BOX, "score": 0.8},
            {"id": "b", "image": IMG_NAME, "box": EDITED, "score": 0.7}])
        pipeline_review.add_detector_candidates(rp)
        s = pipeline_review.segment_unprompted(rp, "mass", allow_external_write=True)
        self.assertEqual((s["n_segmented"], s["n_skipped_existing"]), (2, 0))
        path = (d / IMG_NAME).with_suffix(".json")
        doc = json.loads(path.read_text())
        self.assertEqual(len(doc["shapes"]), 2)
        before = path.read_bytes()
        again = pipeline_review.segment_unprompted(rp, "mass", allow_external_write=True)
        self.assertEqual(again["n_attempted"], 0)
        self.assertEqual(path.read_bytes(), before)


class TestDeleteDraft(_Case):
    def setUp(self):
        super().setUp()
        self.d, _, self.rp = self.make_report("P967")
        self.write_candidates("P967")
        pipeline_review.add_detector_candidates(self.rp)
        pipeline_review.segment_unprompted(self.rp, "mass", allow_external_write=True)
        self.stem = Path(IMG_NAME).stem
        self.js = self.d / f"{self.stem}.json"
        self.base = self.d / "_ai_original" / f"{self.stem}.json"
        self.pred = self.d / "_predictions" / f"{self.stem}_lesion0.png"

    def test_deletes_to_quarantine_not_physical_and_keeps_image(self):
        self.assertTrue(self.js.exists())
        self.assertTrue(self.base.exists())
        self.assertTrue(self.pred.exists())                        # stub 掩膜
        r = pipeline_review.delete_draft(self.rp, "c1", reviewer="星宇", reason="看着不像超声")
        self.assertEqual(r["state"], "human_deleted")
        self.assertFalse(r["already_deleted"])
        self.assertEqual(len(r["moved"]), 3)                       # JSON + AI 基线 + 掩膜
        qdirs = list(self.d.glob("_deleted_drafts_*"))
        self.assertEqual(len(qdirs), 1)
        self.assertEqual(len(list(qdirs[0].glob("*"))), 3)
        for path in (self.js, self.base, self.pred):
            self.assertFalse(path.exists())                        # 已移走（不是物理删）
            self.assertTrue((qdirs[0] / path.name).is_file())
        self.assertTrue((self.d / IMG_NAME).exists())              # 原图不动
        cand = self.cand(self.rp)
        self.assertEqual(cand["state"], "human_deleted")
        self.assertTrue(cand["deleted_at"])
        self.assertEqual(cand["reviewer"], "星宇")
        h = cand["history"][-1]
        self.assertEqual((h["action"], h["reason"]), ("delete_draft", "看着不像超声"))
        self.assertEqual(len(h["moved"]), 3)
        # 已处理但绝不是 accepted
        self.assertEqual(r["unprompted_summary"]["by_state"].get("human_deleted"), 1)
        self.assertEqual(r["unprompted_summary"]["by_state"].get("human_accepted", 0), 0)
        self.assertEqual(r["unprompted_summary"]["queue_status"], "human_reviewed")
        f = next(x for x in pipeline_review.list_folder_reports(self.reports) if x["dir"] == "P967")
        self.assertEqual((f["n_unprompted_reviewed"], f["n_unprompted_accepted"]), (1, 0))

    def test_idempotent_and_id_whitelist(self):
        pipeline_review.delete_draft(self.rp, "c1")
        r = pipeline_review.delete_draft(self.rp, "c1")             # 幂等：不再移动
        self.assertTrue(r["already_deleted"])
        self.assertEqual(r["moved"], [])
        self.assertEqual(len(list(next(self.d.glob("_deleted_drafts_*")).glob("*"))), 3)
        with self.assertRaises(ValueError):
            pipeline_review.delete_draft(self.rp, "nope")          # 只按 id，不接受任意路径

    def test_only_machine_drafts_deletable(self):
        pipeline_review.review_unprompted(self.rp, "c1", "accept", confirmed=True)
        with self.assertRaises(ValueError):
            pipeline_review.delete_draft(self.rp, "c1")            # 人工已接受的不删
        self.assertTrue(self.js.exists())
        # 终态否定后也不可删（保留人工决定）
        self.write_candidates("P967")
        pipeline_review.review_unprompted(self.rp, "c1", "retry", confirmed=True)
        pipeline_review.review_unprompted(self.rp, "c1", "no_lesion", confirmed=True)
        with self.assertRaises(ValueError):
            pipeline_review.delete_draft(self.rp, "c1")
        self.assertTrue(self.js.exists())


class TestPageDeleteDraft(_Case):
    def setUp(self):
        super().setUp()
        self.d, _, self.rp = self.make_report("P968")
        self.write_candidates("P968")
        pipeline_review.add_detector_candidates(self.rp)
        pipeline_review.segment_unprompted(self.rp, "mass", allow_external_write=True)
        self.server, url = page.make_server(self.reports, 0)
        self.base, _, q = url.partition("/?")
        self.token = q.split("=", 1)[1]
        self.port = self.server.server_port
        self.t = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.t.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        super().tearDown()

    def call(self, path, body=None, token=None):
        sep = "&" if "?" in path else "?"
        url = f"{self.base}{path}{sep}token={token if token is not None else self.token}"
        headers = {"Host": f"127.0.0.1:{self.port}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers.update({"Content-Type": "application/json",
                            "X-Review-Token": token if token is not None else self.token})
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_http_delete_endpoint_guard_and_effect(self):
        body = {"dir": "P968", "id": "c1", "reviewer": "本机审核", "reason": "非超声"}
        self.assertEqual(self.call("/api/delete-candidate", body, token="nope")[0], 403)
        self.assertEqual(self.call("/api/delete-candidate", {"dir": "P968", "id": "nope"})[0], 400)
        st, data = self.call("/api/delete-candidate", body)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(data)["state"], "human_deleted")
        self.assertFalse((self.d / IMG_NAME.replace(".png", ".json")).exists())
        self.assertTrue((self.d / IMG_NAME).exists())                # 原图保留
        self.assertEqual(len(list(list(self.d.glob("_deleted_drafts_*"))[0].glob("*"))), 3)
        # 页面列表同步反映
        st, data = self.call("/api/candidates?dir=P968")
        self.assertEqual(st, 200)
        d = json.loads(data)
        self.assertEqual(d["candidates"][0]["state"], "human_deleted")
        self.assertEqual(d["unprompted_summary"]["by_state"].get("human_accepted", 0), 0)
        self.assertEqual(d["unprompted_summary"]["queue_status"], "human_reviewed")


if __name__ == "__main__":
    unittest.main()
