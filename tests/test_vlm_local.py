"""独立VLM入口的无模型测试；只用临时数据，不读取真实影像。"""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "vlm_local.py"
spec = importlib.util.spec_from_file_location("vlm_local_tested", SCRIPT)
vlm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vlm)


class TestVlmLocal(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(vlm.parse_json_reply('{"marker_count":4}'), {"marker_count": 4})

    def test_fenced_json(self):
        self.assertEqual(vlm.parse_json_reply('```json\n{"marker_count":4}\n```'), {"marker_count": 4})

    def test_invalid_reply_not_accepted(self):
        self.assertIsNone(vlm.parse_json_reply("There are four markers."))
        self.assertIsNone(vlm.parse_json_reply('[1,2,3]'))

    def test_remote_input_rejected(self):
        with self.assertRaisesRegex(ValueError, "URL"):
            vlm.local_file("https://example.com/image.png")

    def test_missing_local_path(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                vlm.local_file(Path(directory) / "missing.png")

    def test_offline_forced(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            vlm.configure_offline()
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "1")

    def test_save_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            vlm.save_new_json(path, {"old": True})
            with self.assertRaises(FileExistsError):
                vlm.save_new_json(path, {"old": False})
            self.assertEqual(json.loads(path.read_text()), {"old": True})

    def test_save_missing_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                vlm.save_new_json(Path(directory) / "missing" / "result.json", {})

    def test_missing_prompt_fails_before_inference(self):
        with self.assertRaises(SystemExit):
            vlm.main(["--image", "missing.png"])

    def test_token_budget_fails_before_inference(self):
        with self.assertRaises(SystemExit):
            vlm.main(["--smoke", "--max-tokens", "100000"])


if __name__ == "__main__":
    unittest.main()
