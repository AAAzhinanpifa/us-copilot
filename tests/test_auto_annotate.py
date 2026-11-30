"""自动预标注工作台的最小流程验证（全部合成数据，stub 后端）。"""
import hashlib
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
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from us_copilot_core import auto_annotate, review_app  # noqa: E402


class AutoAnnotateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "患者 source"
        self.source.mkdir()
        for i in range(3):
            image = np.full((180, 240, 3), 70, np.uint8)
            cv2.ellipse(image, (100 + i * 3, 100), (40, 25), 0, 0, 360, (160, 160, 160), -1)
            cv2.imwrite(str(self.source / f"2025010615000000{i}.png"), image)
        self.before = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in self.source.iterdir()}
        self.job = self.root / "workspace" / "jobs" / "job1"
        self.job.mkdir(parents=True)
        self.meta = {"id": "job1", "name": "synthetic", "created_at": "2026", "updated_at": "2026"}
        review_app.write_json(self.job / "job.json", self.meta)

    def tearDown(self):
        self.tmp.cleanup()

    def test_model_status_is_fast_and_explicit(self):
        status = auto_annotate.model_status()
        self.assertIn("available", status)
        self.assertIn("medsam2_present", status)
        self.assertIn("CPU", status["mode"])

    @mock.patch("us_copilot_core.localizer.predict_candidates")
    @mock.patch("us_copilot_core.pipeline_review.segment_two_marks")
    @mock.patch("us_copilot_core.pipeline_review.segment_unprompted")
    @mock.patch("us_copilot_core.folder_pipeline.run_folder")
    @mock.patch("us_copilot_core.auto_annotate.model_status", return_value={"available": True})
    def test_draft_outputs_stay_in_workspace(self, status, run_folder, seg_unprompted, seg_two, predict):
        self.job.joinpath("report", "P0001").mkdir(parents=True)

        def fake_pipeline(folder, out_dir, **kw):
            self.assertTrue(kw["allow_external_write"])
            doc = {"folder_id": "P0001", "source_dir": str(folder), "no_twin": ["20250106150000000.png"],
                   "four_marks_drafts": [], "two_marks_pending": [], "roi": []}
            review_app.write_json(Path(out_dir) / "report.json", doc)
            return doc

        run_folder.side_effect = fake_pipeline

        def fake_predict(image, checkpoint, *, roi=None, **kw):
            p = Path(image)
            self.assertTrue(p.is_file(), f"定位器读不到候选图: {p}")
            self.assertEqual(p.parent.resolve(), self.source.resolve())
            return [{"box": [30, 40, 160, 150], "score": 0.5, "source": "machine_box"}]

        predict.side_effect = fake_predict
        old = os.environ.get("US_BACKEND")
        auto_annotate.generate_drafts(self.source, self.root / "workspace", self.meta,
                                      checkpoint=ROOT / "models" / "MedSAM2" / "checkpoints" / "MedSAM2_2411.pt")
        self.assertEqual(os.environ.get("US_BACKEND"), old)
        self.assertEqual(self.before, {p.name: hashlib.md5(p.read_bytes()).hexdigest()
                                       for p in self.source.iterdir()})
        self.assertTrue(seg_unprompted.called)
        rp = self.job / "report" / "P0001" / "report.json"
        doc = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(len(doc["unprompted_candidates"]), 1)
        self.assertEqual(doc["unprompted_candidates"][0]["state"], "machine_candidate")
        self.assertFalse((self.job / "work" / "input").exists())  # 源目录不依赖链接或复制
        self.assertEqual(len(list(self.job.rglob("*.json"))), 2)

    @mock.patch("us_copilot_core.auto_annotate.model_status", return_value={"available": False})
    def test_missing_models_fails_before_reading_source(self, status):
        with self.assertRaises(FileNotFoundError):
            auto_annotate.generate_drafts(self.source, self.root / "workspace", self.meta)


if __name__ == "__main__":
    unittest.main()
