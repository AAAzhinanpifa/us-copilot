"""人工环节测试：pipeline_review（core）+ scripts/pipeline_review.py（本机 HTTP 页）。

全部 tmp_path 合成图，禁用临床数据目录。用法：python -m pytest tests/test_pipeline_review.py -q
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

from test_folder_pipeline import CLEAN, CROSS2, CROSS4, MEASURED, write_twin_folder  # noqa: E402

import pipeline_review as page  # noqa: E402
from us_copilot_core import folder_pipeline, pipeline_review  # noqa: E402

BOX = [200, 150, 450, 330]


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.out = self.root / "reports"
        self._env = mock.patch.dict(os.environ, {"US_BACKEND": "stub"})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def run_two_marks(self, name="P950"):
        folder = write_twin_folder(self.root / name, CROSS2)
        r = folder_pipeline.run_folder(folder, self.out / name)
        self.assertEqual(r["status"], "two_marks_pending")
        return folder, r, Path(r["report_path"])


class TestSaveHumanBox(_Case):
    def test_requires_explicit_confirmation(self):
        _, r, rp = self.run_two_marks()
        m = r["two_marks_pending"][0]["measured"]
        with self.assertRaises(ValueError):
            pipeline_review.save_human_box(rp, m, BOX, confirmed=False)
        self.assertNotIn("human_box", json.loads(rp.read_text())["two_marks_pending"][0])

    def test_writes_human_box_and_state(self):
        _, r, rp = self.run_two_marks()
        m = r["two_marks_pending"][0]["measured"]
        rec = pipeline_review.save_human_box(rp, m, BOX, confirmed=True, reviewer="星宇")
        self.assertEqual(rec["source"], "human_box")
        self.assertEqual(rec["box"], BOX)
        self.assertTrue(rec["endpoints_inside"])
        doc = json.loads(rp.read_text())
        self.assertEqual(doc["two_marks_pending"][0]["state"], "human_box_ready")
        self.assertEqual(doc["pairs"][0]["classification"], "human_box_ready")
        self.assertEqual(doc["status"], "human_box_ready")        # 全部拉完 → 就绪
        # 两个端点本身不能被当框：端点连线外接框面积为 0
        self.assertNotEqual(rec["box"], [240, 240, 400, 240])

    def test_redraw_keeps_history(self):
        _, r, rp = self.run_two_marks()
        m = r["two_marks_pending"][0]["measured"]
        pipeline_review.save_human_box(rp, m, BOX, confirmed=True)
        rec = pipeline_review.save_human_box(rp, m, [210, 160, 440, 320], confirmed=True)
        self.assertEqual(len(rec["history"]), 1)
        self.assertEqual(rec["history"][0]["box"], BOX)

    def test_bad_boxes_rejected(self):
        _, r, rp = self.run_two_marks()
        m = r["two_marks_pending"][0]["measured"]
        for bad in ([0, 0, 9999, 100], [-5, 10, 100, 100], [100, 100, 104, 300],
                    [100, 100, 100, 300], [1, 2, 3], "box", [1, 2, "a", 4]):
            with self.assertRaises(ValueError, msg=str(bad)):
                pipeline_review.save_human_box(rp, m, bad, confirmed=True)
        self.assertNotIn("human_box", json.loads(rp.read_text())["two_marks_pending"][0])

    def test_swapped_corners_are_normalized(self):
        _, r, rp = self.run_two_marks()
        m = r["two_marks_pending"][0]["measured"]
        rec = pipeline_review.save_human_box(rp, m, [450, 330, 200, 150], confirmed=True)
        self.assertEqual(rec["box"], BOX)

    def test_only_two_marks_entries_accept_boxes(self):
        folder = write_twin_folder(self.root / "P951", CROSS4)
        r = folder_pipeline.run_folder(folder, self.out / "P951")
        with self.assertRaises(ValueError):
            pipeline_review.save_human_box(r["report_path"], r["four_marks_drafts"][0]["measured"],
                                           BOX, confirmed=True)

    def test_endpoints_outside_box_flagged_not_blocked(self):
        _, r, rp = self.run_two_marks()
        m = r["two_marks_pending"][0]["measured"]
        rec = pipeline_review.save_human_box(rp, m, [300, 150, 450, 330], confirmed=True)
        self.assertFalse(rec["endpoints_inside"])      # 端点 (240,240) 在框外：提醒，不拦

    def test_load_report_rejects_path_traversal(self):
        for bad in ("../x", "a/b", "", ".", ".."):
            with self.assertRaises(ValueError):
                pipeline_review.load_report(self.out, bad)


class TestSegmentReady(_Case):
    def test_segments_human_box_and_four_marks_without_overwriting(self):
        folder = write_twin_folder(self.root / "P952", CROSS2)
        write_twin_folder(folder, CROSS4, seed=8, clean_name="20250106153000133.png",
                          measured_name="20250106153010294.png")
        r = folder_pipeline.run_folder(folder, self.out / "P952")
        rp = Path(r["report_path"])
        self.assertEqual((len(r["four_marks_drafts"]), len(r["two_marks_pending"])), (1, 1))
        # 还没人拉框：只分割四标记，两标记继续等
        s0 = pipeline_review.segment_ready(rp, "mass", allow_external_write=True)
        self.assertEqual((s0["n_segmented"], s0["n_waiting_box"], s0["status"]),
                         (1, 1, "two_marks_pending"))
        self.assertFalse((folder / CLEAN).with_suffix(".json").exists())
        pipeline_review.save_human_box(rp, r["two_marks_pending"][0]["measured"], BOX, confirmed=True)
        s1 = pipeline_review.segment_ready(rp, "mass", allow_external_write=True)
        self.assertEqual((s1["n_segmented"], s1["n_waiting_box"], s1["status"]),
                         (1, 0, "completed"))
        js = (folder / CLEAN).with_suffix(".json")
        self.assertTrue(js.exists())
        before = js.read_bytes()
        s2 = pipeline_review.segment_ready(rp, "mass", allow_external_write=True)   # 幂等，不覆盖
        self.assertEqual(s2["n_attempted"], 0)
        self.assertEqual(js.read_bytes(), before)

    def test_existing_json_is_skipped_not_failed(self):
        folder, r, rp = self.run_two_marks("P953")
        js = (folder / CLEAN).with_suffix(".json")
        js.write_text('{"human": "edit"}', encoding="utf-8")
        pipeline_review.save_human_box(rp, r["two_marks_pending"][0]["measured"], BOX, confirmed=True)
        s = pipeline_review.segment_ready(rp, "mass", allow_external_write=True)
        self.assertEqual(s["n_skipped_existing"], 1)
        self.assertEqual(js.read_text(encoding="utf-8"), '{"human": "edit"}')
        self.assertEqual(s["status"], "completed")

    def test_requires_label_and_write_permission(self):
        folder, r, rp = self.run_two_marks("P954")
        pipeline_review.save_human_box(rp, r["two_marks_pending"][0]["measured"], BOX, confirmed=True)
        with self.assertRaises(ValueError):
            pipeline_review.segment_ready(rp, "", allow_external_write=True)
        with self.assertRaises(ValueError):                       # tmp 目录不在 data/patients/
            pipeline_review.segment_ready(rp, "mass")
        self.assertEqual(list(folder.glob("*.json")), [])


class TestCliFolderSegment(_Case):
    def run_cli(self, *argv):
        import contextlib, io
        from us_copilot_core import cli
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with mock.patch.object(sys, "argv", ["us-copilot", *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 1
        return code, out.getvalue(), err.getvalue()

    def test_folder_segment_cli(self):
        folder, r, rp = self.run_two_marks("P956")
        pipeline_review.save_human_box(rp, r["two_marks_pending"][0]["measured"], BOX, confirmed=True)
        code, _, err = self.run_cli("folder-segment", str(rp))
        self.assertNotEqual(code, 0)                       # 缺 label
        code, _, err = self.run_cli("folder-segment", str(rp), "--label", "mass")
        self.assertNotEqual(code, 0)                       # tmp 目录需显式允许写入
        self.assertEqual(list(folder.glob("*.json")), [])
        code, out, err = self.run_cli("folder-segment", str(rp), "--label", "mass",
                                      "--allow-external-write")
        self.assertEqual(code, 0, err)
        self.assertIn("completed", out)
        self.assertTrue((folder / CLEAN).with_suffix(".json").exists())


class TestPage(_Case):
    def setUp(self):
        super().setUp()
        self.folder, self.r, self.rp = self.run_two_marks("P955")
        self.server, url = page.make_server(self.out, 0)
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

    def test_gate_rejects_bad_token_and_host(self):
        self.assertEqual(self.call("/api/folders", token="nope")[0], 403)
        self.assertEqual(self.call("/api/folders", host="evil.example:80")[0], 403)
        self.assertEqual(self.call("/api/folders")[0], 200)

    def test_list_folder_and_images(self):
        st, body, _ = self.call("/api/folders")
        f = json.loads(body)["folders"][0]
        self.assertEqual((f["dir"], f["n_two_marks"], f["n_two_marks_boxed"]), ("P955", 1, 0))
        st, body, _ = self.call("/api/folder?dir=P955")
        self.assertEqual(json.loads(body)["status"], "two_marks_pending")
        for view in ("measured", "clean_twin", "diff"):
            st, body, ctype = self.call(f"/image?dir=P955&pair=0&view={view}")
            self.assertEqual((st, ctype), (200, "image/png"), view)
            img = cv2.imdecode(__import__("numpy").frombuffer(body, "uint8"), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(img)

    def test_image_endpoint_is_whitelisted(self):
        self.assertEqual(self.call("/image?dir=P955&pair=99&view=measured")[0], 400)
        self.assertEqual(self.call("/image?dir=P955&pair=0&view=../../etc/passwd")[0], 400)
        self.assertEqual(self.call("/image?dir=..&pair=0&view=measured")[0], 400)
        self.assertEqual(self.call("/api/folder?dir=../x")[0], 400)

    def test_post_human_box_roundtrip_and_rejections(self):
        m = self.r["two_marks_pending"][0]["measured"]
        st, _, _ = self.call("/api/human_box", {"dir": "P955", "measured": m, "box": BOX,
                                                "confirmed": False})
        self.assertEqual(st, 400)
        st, _, _ = self.call("/api/human_box", {"dir": "P955", "measured": m, "box": BOX,
                                                "confirmed": "yes"})
        self.assertEqual(st, 400)                                  # 只认布尔 True
        st, body, _ = self.call("/api/human_box", {"dir": "P955", "measured": m, "box": BOX,
                                                   "confirmed": True})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["source"], "human_box")
        doc = json.loads(self.rp.read_text())
        self.assertEqual(doc["two_marks_pending"][0]["human_box"]["box"], BOX)
        self.assertEqual(self.call("/api/human_box", {"dir": "P955", "measured": m, "box": BOX,
                                                      "confirmed": True}, token="nope")[0], 403)

    def test_post_segment_guard_and_success(self):
        m = self.r["two_marks_pending"][0]["measured"]
        self.call("/api/human_box", {"dir": "P955", "measured": m, "box": BOX, "confirmed": True})
        st, body, _ = self.call("/api/segment", {"dir": "P955", "label": "mass"})
        self.assertEqual(st, 400)                                  # tmp 目录需显式允许
        st, body, _ = self.call("/api/segment", {"dir": "P955", "label": "mass",
                                                 "allow_external_write": True})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["status"], "completed")
        self.assertTrue((self.folder / CLEAN).with_suffix(".json").exists())


if __name__ == "__main__":
    unittest.main()
