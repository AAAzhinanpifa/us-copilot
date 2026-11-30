"""Windows 绿色审查版的跨平台核心测试（全部合成数据、临时工作区）。"""
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from us_copilot_core import review_app  # noqa: E402


class PortableReviewTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.source = self.root / "中文 病例 source"
        self.source.mkdir()
        image = np.full((120, 160, 3), 50, np.uint8)
        cv2.ellipse(image, (80, 60), (30, 20), 0, 0, 360, (150, 150, 150), -1)
        self.image = self.source / "image one.png"
        from us_copilot_core.review_image_io import imwrite
        self.assertTrue(imwrite(self.image, image))
        self.annotation = self.image.with_suffix(".json")
        self.annotation.write_text(json.dumps({
            "version": "5.0.1", "flags": {}, "shapes": [{
                "label": "mass", "points": [[40, 40], [110, 40], [110, 80], [40, 80]],
                "shape_type": "polygon", "group_id": None, "flags": {}}],
            "imagePath": self.image.name, "imageData": None,
            "imageWidth": 160, "imageHeight": 120}), encoding="utf-8")
        self.workspace = self.root / "workspace"
        self.server, self.url = review_app.make_server(self.workspace)
        self.base, self.token = self.url.split("/?token=")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.before_image = self.image.read_bytes()
        self.before_json = self.annotation.read_bytes()

    def tearDown(self):
        self.server.app.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self._tmp.cleanup()

    def call(self, path="/", body=None, token=None):
        token = self.token if token is None else token
        url = self.base + path + ("&" if "?" in path else "?") + "token=" + token
        headers = {}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers = {"Content-Type": "application/json", "X-Review-Token": token}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=20) as resp:
                return resp.status, resp.read(), resp.headers.get("Content-Type")
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers.get("Content-Type")

    def import_job(self):
        job = review_app.create_job(self.workspace, self.source)
        return job, self.base + review_app.review_page(job["id"], self.token)

    def test_import_open_save_restart_export(self):
        job, url = self.import_job()
        self.assertEqual(job["counts"]["n_items"], 1)
        with urllib.request.urlopen(url, timeout=20) as resp:
            self.assertEqual(resp.status, 200)
            page = resp.read().decode()
        self.assertIn('id="cvs"', page)
        self.assertNotIn(str(self.source), page)
        status, body, _ = self.call(f"/review/{job['id']}/api/items")
        items = json.loads(body)["items"]
        self.assertEqual((status, len(items)), (200, 1))
        # API 仍需白名单 id，只读源图片和源 JSON。
        shapes = [[45, 42], [115, 42], [115, 85], [45, 85]]
        status, body, _ = self.call(f"/review/{job['id']}/api/save", {
            "id": items[0]["id"], "verdict": "edited",
            "shapes": [{"label": "mass", "points": shapes}]})
        self.assertEqual(status, 200)
        saved = next((self.workspace / "jobs" / job["id"] / "annotations").rglob("*.json"))
        self.assertEqual(json.loads(saved.read_text())["shapes"][0]["points"], shapes)
        self.assertEqual(self.image.read_bytes(), self.before_image)
        self.assertEqual(self.annotation.read_bytes(), self.before_json)
        # 关闭内嵌终审再重开，沙箱和判定仍在。
        self.server.app.close()
        self.server.app.exiting = False
        status, body, _ = self.call(f"/review/{job['id']}/api/shapes?id=0")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["edited"])
        # 导出到空目录，结果不依赖源 JSON 是否被修改。
        out = self.root / "exported"
        log = self.server.app.export(job["id"], out)
        self.assertEqual((log["n_exported"], log["n_edited"]), (1, 1))
        exported_json = next(p for p in out.rglob("*.json") if p.name != "export_log.json")
        self.assertEqual(json.loads(exported_json.read_text())["shapes"][0]["points"], shapes)
        self.assertEqual(len(list(out.rglob("*.png"))), 1)

    def test_workspace_lists_do_not_leak_source_or_token(self):
        job, _ = self.import_job()
        status, body, _ = self.call("/api/jobs")
        doc = json.loads(body)
        self.assertEqual(doc["jobs"][0]["id"], job["id"])
        self.assertNotIn(str(self.source), body.decode())
        self.assertNotIn(self.token, body.decode())
        self.assertEqual(self.call("/api/jobs", token="bad")[0], 403)
        self.assertEqual(self.call(f"/review/{job['id']}/api/items", token="bad")[0], 403)

    def test_rejects_missing_or_invalid_import(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            review_app.create_job(self.workspace, empty)
        self.annotation.write_text("[]", encoding="utf-8")
        with self.assertRaises(ValueError):
            review_app.create_job(self.workspace, self.source)
        self.assertFalse((self.workspace / "jobs").exists() and any((self.workspace / "jobs").iterdir()))

    def test_export_requires_empty_directory(self):
        job, _ = self.import_job()
        out = self.root / "occupied"
        out.mkdir()
        (out / "keep.txt").write_text("keep", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.server.app.export(job["id"], out)
        self.assertEqual((out / "keep.txt").read_text(), "keep")

    def test_launcher_and_build_script_are_windows_portable(self):
        bat = (ROOT / "packaging/windows/Start-US-Copilot.bat").read_text(encoding="utf-8")
        self.assertIn("runtime\\python.exe", bat)
        self.assertIn("%~dp0workspace", bat)
        self.assertNotIn("/Users/", bat)
        builder = (ROOT / "packaging/windows/build_portable.py").read_text(encoding="utf-8")
        self.assertIn("opencv-python-headless", builder)
        self.assertIn("python-{PYTHON_VERSION}-embed-amd64.zip", builder)
        self.assertIn('"auto_annotate.py"', builder)  # 仅审查版也要能回答模型状态
        portable = (ROOT / "us_copilot_core/review_app.py").read_text(encoding="utf-8")
        self.assertIn("FolderBrowserDialog", portable)   # Windows 不依赖 Tk
        self.assertIn('style.display=has?"":"none"', portable)  # 无模型时隐藏模型按钮
        self.assertNotIn("torch", builder)


if __name__ == "__main__":
    unittest.main()
