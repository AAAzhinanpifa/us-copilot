"""使用页：只生成报告，并按报告状态写出下一步。"""
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import app_home  # noqa: E402
from test_folder_pipeline import CROSS4, write_twin_folder  # noqa: E402


class TestExplain(unittest.TestCase):
    def test_two_marks_are_not_a_drawing_step(self):
        kind, text = app_home.explain({"status": "two_marks_pending", "n_two_marks": 2,
                                       "n_two_marks_boxed": 0})
        self.assertNotEqual(kind, "person")
        self.assertNotIn("拉框", text)
        self.assertNotIn("拖框", text)
        self.assertEqual(text, "两标记")


class TestHomePage(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {"US_BACKEND": "stub"})
        self._env.start()
        self.root = Path(self.id().replace(".", "_"))
        # 报告写到临时目录，不进仓库的 data/_qc
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.reports = Path(self._tmp.name) / "reports"
        self.server, url = app_home.make_server(self.reports, 0)
        self.base, _, query = url.partition("/?")
        self.token = query.split("=", 1)[1]
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()
        self._env.stop()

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
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def test_gate_and_empty_cases(self):
        self.assertEqual(self.call("/api/cases", token="nope")[0], 403)
        self.assertEqual(self.call("/api/cases", host="evil.example")[0], 403)
        status, body = self.call("/")
        self.assertEqual(status, 200)
        self.assertIn("加入文件夹".encode(), body)
        self.assertNotIn("拉框".encode(), body)
        self.assertNotIn("拖框".encode(), body)
        status, body = self.call("/api/cases")
        self.assertEqual(json.loads(body)["cases"], [])

    def test_run_writes_a_report_without_segment(self):
        folder = write_twin_folder(Path(self._tmp.name) / "P971", CROSS4)
        self.assertEqual(self.call("/api/run", {"folder": "/no/such/folder"})[0], 400)
        status, body = self.call("/api/run", {"folder": str(folder)})
        self.assertEqual(status, 200, body)
        command = json.loads(body)["command"]
        self.assertIn("folder-pipeline", command)
        self.assertNotIn("--segment", command)
        for _ in range(80):
            job = json.loads(self.call("/api/job")[1])
            if job["state"] != "running":
                break
            threading.Event().wait(0.25)
        else:
            self.fail(job.get("tail"))
        self.assertEqual(job["state"], "done", job.get("tail"))
        cases = json.loads(self.call("/api/cases")[1])["cases"]
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["folder_id"], "P971")
        self.assertEqual(cases[0]["n_four_marks"], 1)
        self.assertEqual(cases[0]["status_label"], "四标记草稿")
        self.assertNotIn("拉框", cases[0]["next_text"])


if __name__ == "__main__":
    unittest.main()
