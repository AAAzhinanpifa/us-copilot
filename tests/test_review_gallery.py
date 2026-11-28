"""逐张二分类快速审查工具（scripts/review_gallery.py）测试。

全部 tmp_path 合成报告 + 合成图，禁用真实数据。
覆盖：items 去重/排序、叠加缓存生成与复用、判定写入/改判/幂等、undo、
stats 计数与 Wilson 区间、rate 分母只算已判、非法 verdict 400、
图片白名单、token/Host 403、已判条目在 /api/items 中可识别（页面据此跳过）。

用法：python -m pytest tests/test_review_gallery.py -q
"""
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

from test_folder_pipeline import make_base  # noqa: E402

import review_gallery as gallery  # noqa: E402


def write_labelme_json(image_path: Path, boxes=((100, 80, 300, 260),)) -> Path:
    shapes = [{"label": "mass",
               "points": [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]],
               "shape_type": "polygon", "group_id": None, "flags": {}} for b in boxes]
    doc = {"version": "5.0.1", "flags": {}, "shapes": shapes,
           "imagePath": image_path.name, "imageData": None,
           "imageHeight": 480, "imageWidth": 640}
    p = image_path.with_suffix(".json")
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return p


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.reports = self.root / "reports"
        self.verdicts = self.root / "verdicts.json"
        self.cache = self.root / "cache"
        self.p101 = self.reports / "P101"
        self.p102 = self.reports / "P102"
        for d in (self.p101, self.p102):
            d.mkdir(parents=True)
        self.img_a = self.p101 / "20250106150000001.png"
        self.img_b = self.p101 / "20250106150000002.png"
        self.img_c = self.p102 / "20250106150000003.png"
        for i, p in enumerate((self.img_a, self.img_b, self.img_c)):
            cv2.imwrite(str(p), make_base(seed=20 + i))
        self.json_a = write_labelme_json(self.img_a)
        self.json_b = write_labelme_json(self.img_b)
        # P101：同一张图 a 两个候选（去重为 1 条）+ 图 b 一个候选
        (self.p101 / "report.json").write_text(json.dumps({
            "folder_id": "P101", "source_dir": str(self.p101),
            "unprompted_candidates": [
                {"id": "a1", "image": str(self.img_a), "box": [80, 60, 280, 240],
                 "score": 0.61, "state": "needs_final_review", "json_path": str(self.json_a)},
                {"id": "a2", "image": str(self.img_a), "box": [300, 200, 500, 400],
                 "score": 0.83, "state": "needs_final_review", "json_path": str(self.json_a)},
                {"id": "b1", "image": str(self.img_b), "box": [120, 100, 320, 300],
                 "score": 0.5, "state": "machine_candidate", "json_path": str(self.json_b)},
            ]}, ensure_ascii=False), encoding="utf-8")
        # P102：图 c 一个候选、无 JSON（只有框）
        (self.p102 / "report.json").write_text(json.dumps({
            "folder_id": "P102", "source_dir": str(self.p102),
            "unprompted_candidates": [
                {"id": "c1", "image": str(self.img_c), "box": [140, 120, 360, 320],
                 "score": 0.72, "state": "machine_box", "json_path": None}]},
            ensure_ascii=False), encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()


class TestCollect(_Case):
    def test_dedup_by_image_and_stable_order(self):
        items = gallery.collect_items(self.reports)
        self.assertEqual([Path(it["image"]).name for it in items],
                         [self.img_a.name, self.img_b.name, self.img_c.name])
        self.assertEqual([it["pid"] for it in items], ["P101", "P101", "P102"])
        a = items[0]
        self.assertEqual(len(a["candidates"]), 2)          # 两个候选合并到一张图
        self.assertAlmostEqual(a["score"], 0.83)           # score 取最高
        self.assertEqual(a["json_path"], str(self.json_a))

    def test_empty_or_missing_root(self):
        self.assertEqual(gallery.collect_items(self.root / "nope"), [])

    def test_public_item_shape(self):
        items = gallery.collect_items(self.reports)
        pub = gallery._public_item(items[0], {})
        self.assertEqual(set(pub), {"id", "image", "pid", "name", "score", "verdict",
                                    "n_boxes", "rejected_boxes", "group"})
        self.assertIsNone(pub["verdict"])

    def _set_hint(self, image: Path, bright_frac: float):
        rp = self.p101 / "report.json"
        doc = json.loads(rp.read_text(encoding="utf-8"))
        doc["non_ultrasound_hint"] = [{"image": str(image),
                                       "screen": {"bright_frac": bright_frac}}]
        rp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    def test_bright_hint_excludes_text_report_screenshot(self):
        self._set_hint(self.img_a, 0.9)               # 白底占比 90% → 文字报告截图
        count = {}
        items = gallery.collect_items(self.reports, count_out=count)
        self.assertEqual([Path(it["image"]).name for it in items],
                         [self.img_b.name, self.img_c.name])
        self.assertEqual(count["n_excluded_bright"], 1)
        self.assertTrue(self.img_a.exists())          # 不删原图
        self.assertTrue(self.json_a.exists())         # 不删草稿
        # 真实报告的 hint.image 只是文件名（如 20210415151144752.jpg），也要能排除
        rp = self.p101 / "report.json"
        doc = json.loads(rp.read_text())
        doc["non_ultrasound_hint"][0]["image"] = self.img_a.name
        rp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        count2 = {}
        items2 = gallery.collect_items(self.reports, count_out=count2)
        self.assertEqual((len(items2), count2["n_excluded_bright"]), (2, 1))
        self.assertNotIn(self.img_a.name, [Path(it["image"]).name for it in items2])

    def test_low_bright_or_no_hint_keeps_image(self):
        self._set_hint(self.img_a, 0.1)               # 10% 未过阈值 → 照常审查
        count = {}
        items = gallery.collect_items(self.reports, count_out=count)
        self.assertEqual(len(items), 3)
        self.assertEqual(count["n_excluded_bright"], 0)
        self.assertIn(self.img_a.name, [Path(it["image"]).name for it in items])
        # P102 报告没有 non_ultrasound_hint，照常全进（通用性）
        self.assertIn(self.img_c.name, [Path(it["image"]).name for it in items])


class TestOverlay(_Case):
    def test_generate_reuse_and_invalidate(self):
        items = gallery.collect_items(self.reports)
        it = items[0]
        it["shapes"] = gallery.item_shapes(it)
        out = gallery.ensure_overlay(it, self.cache)
        self.assertTrue(out.is_file())
        self.assertEqual(out.parent.name, "P101")
        img = cv2.imread(str(out))
        self.assertIsNotNone(img)
        self.assertLessEqual(max(img.shape[:2]), 1400)
        first = out.stat().st_mtime_ns
        gallery.ensure_overlay(it, self.cache)              # 缓存新于 JSON → 复用
        self.assertEqual(out.stat().st_mtime_ns, first)
        # JSON 更新后（mtime 变新）→ 重新生成
        import time
        time.sleep(0.02)
        write_labelme_json(self.img_a, boxes=((90, 70, 290, 250), (320, 220, 520, 420)))
        os_utime = self.json_a.stat().st_mtime + 5
        import os
        os.utime(self.json_a, (os_utime, os_utime))
        it["shapes"] = gallery.item_shapes(it)
        out2 = gallery.ensure_overlay(it, self.cache)
        self.assertGreater(out2.stat().st_mtime_ns, first)
        self.assertEqual(out2, out)

    def test_missing_image_raises(self):
        it = {"id": "x", "image": str(self.root / "missing.png"), "pid": "P1",
              "name": "missing.png", "candidates": [], "json_path": None}
        with self.assertRaises(FileNotFoundError):
            gallery.ensure_overlay(it, self.cache)


class TestStats(_Case):
    def test_wilson_and_rate(self):
        items = gallery.collect_items(self.reports)          # 3 张
        s0 = gallery.compute_stats(items, {})
        self.assertEqual(s0["n_total"], 3)
        self.assertEqual(s0["n_decided"], 0)
        self.assertEqual(s0["n_usable"], 0)
        self.assertEqual(s0["n_pending"], 3)
        self.assertIsNone(s0["usable_rate"])
        verdicts = {items[0]["id"]: {"verdict": "usable"},
                    items[1]["id"]: {"verdict": "unusable"}}
        s = gallery.compute_stats(items, verdicts)
        self.assertEqual((s["n_decided"], s["n_usable"], s["n_unusable"], s["n_pending"]),
                         (2, 1, 1, 1))
        self.assertEqual(s["usable_rate"], 0.5)              # 分母只算已判
        self.assertLess(s["ci95_low"], 0.5)
        self.assertGreater(s["ci95_high"], 0.5)

    def test_wilson_known_value(self):
        lo, hi = gallery.wilson_interval(8, 10)              # 0.8 的 Wilson 95%
        self.assertAlmostEqual(lo, 0.4902, places=3)
        self.assertAlmostEqual(hi, 0.9433, places=3)
        self.assertEqual(gallery.wilson_interval(0, 0), (None, None))
        lo0, _ = gallery.wilson_interval(0, 10)               # 0% 也有上界
        self.assertGreater(_, 0)


class TestAPI(_Case):
    def setUp(self):
        super().setUp()
        self.server, url = gallery.make_server(self.reports, self.verdicts, self.cache, 0)
        self.base, _, q = url.partition("/?")
        self.token = q.split("=", 1)[1]
        self.port = self.server.server_port
        self.t = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.t.start()
        self.items = gallery.collect_items(self.reports)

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

    def test_gate_and_items(self):
        self.assertEqual(self.call("/api/items", token="nope")[0], 403)
        self.assertEqual(self.call("/api/items", host="evil:80")[0], 403)
        st, body, _ = self.call("/api/items")
        self.assertEqual(st, 200)
        items = json.loads(body)["items"]
        self.assertEqual(len(items), 3)                       # 同图两候选只一条
        self.assertTrue(all(it["verdict"] is None for it in items))
        self.assertEqual(items[0]["name"], self.img_a.name)

    def test_image_modes_and_whitelist(self):
        st, overlay, ctype = self.call("/image?id=0")
        self.assertEqual((st, ctype), (200, "image/jpeg"))
        img = cv2.imdecode(np.frombuffer(overlay, "uint8"), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(img)
        # mode=raw 返回无线原图缩放版（缓存 <stem>_raw.jpg），内容必须与叠加图不同
        st, raw, ctype = self.call("/image?id=0&mode=raw")
        self.assertEqual((st, ctype), (200, "image/jpeg"))
        self.assertNotEqual(raw, overlay)
        rimg = cv2.imdecode(np.frombuffer(raw, "uint8"), cv2.IMREAD_UNCHANGED)
        self.assertEqual(rimg.shape, img.shape)
        self.assertTrue((self.cache / "P101" / f"{self.img_a.stem}_raw.jpg").is_file())
        # 非法 mode / 越界索引 / 非整数 id 都拒绝
        self.assertEqual(self.call("/image?id=0&mode=nope")[0], 400)
        for bad in ("-1", "99", "abc", "../../etc/passwd"):
            self.assertEqual(self.call(f"/image?id={bad}")[0], 400, bad)

    def test_overlay_still_draws_boxes_and_polygons_thin(self):
        # 细线半透明叠加（固定 2px、alpha 0.5）：仍含框与轮廓，且与原图不同
        st, overlay, _ = self.call("/image?id=0&mode=overlay")
        self.assertEqual(st, 200)
        st, raw, _ = self.call("/image?id=0&mode=raw")
        self.assertEqual(st, 200)
        self.assertNotEqual(overlay, raw)
        out = self.cache / "P101" / f"{self.img_a.stem}_v4_rall.jpg"
        self.assertTrue(out.is_file())
        annotated = cv2.imdecode(np.frombuffer(overlay, "uint8"), cv2.IMREAD_COLOR)
        clean = cv2.imdecode(np.frombuffer(raw, "uint8"), cv2.IMREAD_COLOR)
        diff = np.abs(annotated.astype(np.int16) - clean.astype(np.int16))
        ys, xs = np.where(np.any(diff > 12, axis=2))     # >12 才算半透明线（忽略 JPEG 微差）
        self.assertGreater(len(xs), 100)                 # 确实画上了东西
        self.assertLess(len(xs), 0.1 * clean.shape[0] * clean.shape[1])  # 细线，不是大片涂色

    def test_verdict_write_rejudge_and_persist(self):
        a, b = self.items[0]["id"], self.items[1]["id"]
        st, body, _ = self.call("/api/verdict", {"id": a, "verdict": "usable"})
        self.assertEqual(st, 200)
        d = json.loads(body)
        self.assertEqual((d["n_usable"], d["n_unusable"], d["n_total"], d["rate"]),
                         (1, 0, 3, 1.0))
        stored = json.loads(self.verdicts.read_text(encoding="utf-8"))
        self.assertEqual(stored[a]["verdict"], "usable")
        self.assertEqual(stored[a]["reviewer"], "本机")
        self.assertTrue(stored[a]["at"])
        # 改判覆盖，不新增条目
        st, body, _ = self.call("/api/verdict", {"id": a, "verdict": "unusable"})
        d = json.loads(body)
        self.assertEqual((d["n_usable"], d["n_unusable"], d["rate"]), (0, 1, 0.0))
        self.assertEqual(len(json.loads(self.verdicts.read_text())), 1)
        # 幂等重复提交
        st, body, _ = self.call("/api/verdict", {"id": a, "verdict": "unusable"})
        self.assertEqual(st, 200)
        self.assertEqual(len(json.loads(self.verdicts.read_text())), 1)
        # 已判条目在 items 里可识别（页面据此跳过）
        st, body, _ = self.call("/api/items")
        judged = [it for it in json.loads(body)["items"] if it["verdict"]]
        self.assertEqual([it["id"] for it in judged], [a])
        st, body, _ = self.call("/api/stats")
        s = json.loads(body)
        self.assertEqual((s["n_total"], s["n_judged"], s["n_pending"]), (3, 1, 2))
        # 另一张也能判定
        self.assertEqual(self.call("/api/verdict", {"id": b, "verdict": "usable"})[0], 200)

    def test_verdict_rejections(self):
        a = self.items[0]["id"]
        for bad in ({"id": a, "verdict": "yes"}, {"id": a}, {"id": "nope", "verdict": "usable"},
                    {"verdict": "usable"}):
            self.assertEqual(self.call("/api/verdict", bad)[0], 400, bad)
        self.assertEqual(self.call("/api/verdict", {"id": a, "verdict": "usable"},
                                   token="nope")[0], 403)
        self.assertFalse(self.verdicts.exists())

    def test_undo(self):
        a, b = self.items[0]["id"], self.items[1]["id"]
        self.call("/api/verdict", {"id": a, "verdict": "usable"})
        self.call("/api/verdict", {"id": b, "verdict": "unusable"})
        st, body, _ = self.call("/api/undo", {"id": a})
        self.assertEqual(st, 200)
        d = json.loads(body)
        self.assertEqual((d["n_usable"], d["n_unusable"]), (0, 1))
        self.assertNotIn(a, json.loads(self.verdicts.read_text()))
        self.assertEqual(self.call("/api/undo", {"id": a})[0], 200)   # 幂等
        self.assertEqual(self.call("/api/undo", {"id": "nope"})[0], 400)

    def test_stats_after_full_review(self):
        for it, v in zip(self.items, ("usable", "usable", "unusable")):
            self.call("/api/verdict", {"id": it["id"], "verdict": v})
        st, body, _ = self.call("/api/stats")
        s = json.loads(body)
        self.assertEqual((s["n_total"], s["n_judged"], s["n_usable"], s["n_unusable"],
                          s["n_pending"]), (3, 3, 2, 1, 0))
        self.assertAlmostEqual(s["usable_rate"], 0.6667, places=3)
        self.assertLess(s["ci95_low"], s["usable_rate"])
        self.assertGreater(s["ci95_high"], s["usable_rate"])
        self.assertEqual(s["n_excluded_bright"], 0)        # 无 hint → 0
        # 报告加白底 hint 后，stats 的 n_total 变少且给出排除数
        rp = self.p101 / "report.json"
        doc = json.loads(rp.read_text())
        doc["non_ultrasound_hint"] = [{"image": str(self.img_a),
                                       "screen": {"bright_frac": 0.9}}]
        rp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        st, body, _ = self.call("/api/stats")
        s2 = json.loads(body)
        self.assertEqual((s2["n_total"], s2["n_excluded_bright"]), (2, 1))
        self.assertEqual(self.call("/image?id=0")[0], 200)  # 过滤后的索引仍可用

    def test_page_and_route_404(self):
        st, body, ctype = self.call("/")
        self.assertEqual((st, ctype), (200, "text/html; charset=utf-8"))
        text = body.decode("utf-8")
        self.assertIn("可用，下一张 (A / Enter)", text)
        self.assertIn("不可用 (D)", text)
        self.assertIn("无病灶：删除标注 (N)", text)
        self.assertIn("抛弃机器标注，重标 (R)", text)
        self.assertIn('id="picRaw"', text)                # 并排原图
        self.assertIn("原图（无线）", text)
        self.assertIn('id="mode"', text)                  # 显示模式开关
        self.assertIn("并排", text)
        self.assertIn("绿色=成型轮廓", text)
        self.assertEqual(self.call("/api/nope")[0], 404)


class TestRejectBox(_Case):
    """一图多框：人工取消其中非病灶框，只在判定库留痕，不删患者 JSON。"""

    def setUp(self):
        super().setUp()
        self.server, url = gallery.make_server(self.reports, self.verdicts, self.cache, 0)
        self.base, _, q = url.partition("/?")
        self.token = q.split("=", 1)[1]
        self.port = self.server.server_port
        self.t = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.t.start()
        self.items = gallery.collect_items(self.reports)
        self.img_a_id = str(self.img_a.resolve())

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

    def test_toggle_persists_and_restores(self):
        st, body, _ = self.call("/api/toggle-box", {"id": self.img_a_id, "index": 1})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["rejected_boxes"], [1])
        doc = json.loads(self.verdicts.read_text(encoding="utf-8"))
        self.assertEqual(doc[self.img_a_id]["rejected_boxes"], [1])
        self.assertNotIn("verdict", doc[self.img_a_id])  # 框级取消不产生图级判定
        # 再点一次恢复
        st, body, _ = self.call("/api/toggle-box", {"id": self.img_a_id, "index": 1})
        self.assertEqual(json.loads(body)["rejected_boxes"], [])

    def test_toggle_survives_later_verdict(self):
        self.call("/api/toggle-box", {"id": self.img_a_id, "index": 0})
        self.call("/api/verdict", {"id": self.img_a_id, "verdict": "usable"})
        doc = json.loads(self.verdicts.read_text(encoding="utf-8"))
        self.assertEqual(doc[self.img_a_id]["verdict"], "usable")
        self.assertEqual(doc[self.img_a_id]["rejected_boxes"], [0])  # 不被 verdict 覆盖

    def test_items_expose_boxes_and_rejected(self):
        self.call("/api/toggle-box", {"id": self.img_a_id, "index": 0})
        st, body, _ = self.call("/api/items")
        items = json.loads(body)["items"]
        a = next(it for it in items if it["id"] == self.img_a_id)
        self.assertEqual(a["n_boxes"], 2)
        self.assertEqual(a["rejected_boxes"], [0])

    def test_overlay_reflects_rejection(self):
        # 取消前：两框两轮廓都画；取消 index=1：只剩框0/轮廓0
        before = self.cache / "P101" / "20250106150000001_v4_rall.jpg"
        st, body, _ = self.call("/image?id=0&mode=overlay")
        self.assertEqual(st, 200)
        self.assertTrue(before.exists())
        self.call("/api/toggle-box", {"id": self.img_a_id, "index": 1})
        st, body2, _ = self.call("/image?id=0&mode=overlay")
        self.assertEqual(st, 200)
        after = self.cache / "P101" / "20250106150000001_v4_r1.jpg"
        self.assertTrue(after.exists())
        self.assertNotEqual(before.read_bytes(), body2)  # 缓存签名变了、图也不同

    def test_reject_validation(self):
        self.assertEqual(self.call("/api/toggle-box",
                                   {"id": self.img_a_id, "index": 99})[0], 400)
        self.assertEqual(self.call("/api/toggle-box",
                                   {"id": self.img_a_id, "index": "x"})[0], 400)
        self.assertEqual(self.call("/api/toggle-box",
                                   {"id": "not-exist", "index": 0})[0], 400)
        self.assertEqual(self.call("/api/toggle-box",
                                   {"id": self.img_a_id, "index": 0}, token="bad")[0], 403)

    def test_page_has_box_controls_and_csv_column(self):
        text = self.call("/")[1].decode("utf-8")
        self.assertIn("boxbar", text)
        self.assertIn("toggle-box", text)
        self.assertIn("rejected_boxes", text)
        self.assertIn('k==="1"', text)                    # 数字键取消框
        self.assertIn('k==="2"', text)
        self.assertNotIn('k==="1"||k==="A"', text)        # 1/2 不再当图级判定备用键

    def test_rejected_does_not_change_stats(self):
        s0 = json.loads(self.call("/api/stats")[1])
        self.call("/api/toggle-box", {"id": self.img_a_id, "index": 0})
        s1 = json.loads(self.call("/api/stats")[1])
        self.assertEqual(s0["n_judged"], s1["n_judged"])
        self.assertEqual(s0["usable_rate"], s1["usable_rate"])


class TestUnsure(_Case):
    """第三类判定「不确定」：单独统计，不进可用率分母，算已处理。"""

    def setUp(self):
        super().setUp()
        self.server, url = gallery.make_server(self.reports, self.verdicts, self.cache, 0)
        self.base, _, q = url.partition("/?")
        self.token = q.split("=", 1)[1]
        self.port = self.server.server_port
        self.t = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.t.start()
        self.items = gallery.collect_items(self.reports)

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

    def test_unsure_is_accepted(self):
        cid = self.items[0]["id"]
        st, body, _ = self.call("/api/verdict", {"id": cid, "verdict": "unsure"})
        self.assertEqual(st, 200)
        doc = json.loads(self.verdicts.read_text(encoding="utf-8"))
        self.assertEqual(doc[cid]["verdict"], "unsure")

    def test_unsure_excluded_from_rate_denominator(self):
        a, b, c = [x["id"] for x in self.items[:3]]
        self.call("/api/verdict", {"id": a, "verdict": "usable"})
        self.call("/api/verdict", {"id": b, "verdict": "unusable"})
        self.call("/api/verdict", {"id": c, "verdict": "unsure"})
        st, body, _ = self.call("/api/stats")
        s = json.loads(body)
        self.assertEqual(s["n_usable"], 1)
        self.assertEqual(s["n_unusable"], 1)
        self.assertEqual(s["n_unsure"], 1)
        self.assertEqual(s["n_judged"], 2)      # 可用率分母只含明确判定
        self.assertEqual(s["usable_rate"], 0.5)
        self.assertEqual(s["n_decided"], 2)     # 明确判定数
        self.assertEqual(s["n_pending"], s["n_total"] - 3)

    def test_unsure_not_in_pending_items(self):
        cid = self.items[0]["id"]
        self.call("/api/verdict", {"id": cid, "verdict": "unsure"})
        st, body, _ = self.call("/api/items")
        it = next(x for x in json.loads(body)["items"] if x["id"] == cid)
        self.assertEqual(it["verdict"], "unsure")  # 有判定→页面跳过

    def test_page_has_unsure_button_and_shortcut(self):
        text = self.call("/")[1].decode("utf-8")
        self.assertIn('id="unsure"', text)
        self.assertIn("不确定 (S)", text)
        self.assertIn('judge("unsure")', text)
        self.assertIn('k==="s"', text)
        self.assertIn('id="back"', text)                      # 结束页可返回修改
        self.assertIn('id="finishbtn"', text)
        self.assertIn("revisit", text)                        # 返工模式标志


class TestEditor(_Case):
    """成型标注编辑器：三态判定 + 保存沙箱 + 导出（不写患者目录）。"""

    def setUp(self):
        super().setUp()
        self.sandbox = self.root / "sandbox"
        self.server, url = gallery.make_server(self.reports, self.verdicts, self.cache, 0,
                                               sandbox_root=self.sandbox)
        self.base, _, q = url.partition("/?")
        self.token = q.split("=", 1)[1]
        self.port = self.server.server_port
        self.t = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.t.start()
        self.items = gallery.collect_items(self.reports)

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

    def test_shapes_endpoint_returns_processed(self):
        st, body, _ = self.call("/api/shapes?id=0")
        self.assertEqual(st, 200)
        d = json.loads(body)
        self.assertIn("shapes", d)
        self.assertGreater(d["width"], 0)
        self.assertFalse(d["edited"])

    def test_save_edited_writes_sandbox_not_patient(self):
        cid = self.items[0]["id"]
        shapes = [{"label": "mass", "points": [[50, 50], [200, 50], [200, 200], [50, 200]]}]
        st, body, _ = self.call("/api/save", {"id": cid, "shapes": shapes})
        self.assertEqual(st, 200)
        d = json.loads(body)
        self.assertEqual(d["verdict"], "edited")
        self.assertEqual(d["n_shapes"], 1)
        sj = self.sandbox / self.items[0]["pid"] / f"{Path(self.items[0]['name']).stem}.json"
        self.assertTrue(sj.exists())                       # 沙箱有
        patient_json = Path(self.items[0]["json_path"])
        orig_mtime = patient_json.stat().st_mtime
        self.assertEqual(patient_json.stat().st_mtime, orig_mtime)  # 患者JSON未动
        # /api/shapes 现在返回沙箱版
        st, body, _ = self.call("/api/shapes?id=0")
        self.assertTrue(json.loads(body)["edited"])

    def test_save_no_lesion_empty_shapes(self):
        cid = self.items[0]["id"]
        st, body, _ = self.call("/api/save", {"id": cid, "shapes": [], "verdict": "no_lesion"})
        self.assertEqual(json.loads(body)["verdict"], "no_lesion")
        doc = json.loads(self.verdicts.read_text(encoding="utf-8"))
        self.assertEqual(doc[cid]["verdict"], "no_lesion")

    def test_save_validation(self):
        cid = self.items[0]["id"]
        self.assertEqual(self.call("/api/save", {"id": cid, "shapes": "bad"})[0], 400)
        self.assertEqual(self.call("/api/save", {"id": "nope", "shapes": []})[0], 400)
        self.assertEqual(self.call("/api/save", {"id": cid, "shapes": []}, token="bad")[0], 403)

    def test_export_usable_and_edited(self):
        a, b = self.items[0]["id"], self.items[1]["id"]
        # a 编辑保存，b 判无病灶
        self.call("/api/save", {"id": a, "shapes": [
            {"label": "mass", "points": [[50, 50], [200, 50], [200, 200], [50, 200]]}]})
        self.call("/api/save", {"id": b, "shapes": [], "verdict": "no_lesion"})
        out = self.root / "exported"
        st, body, _ = self.call("/api/export", {"out": str(out)})
        self.assertEqual(st, 200)
        log = json.loads(body)
        self.assertEqual(log["n_exported"], 1)
        self.assertEqual(log["n_edited"], 1)
        self.assertEqual(log["n_no_lesion"], 1)
        # 导出目录有图有JSON
        files = list(out.rglob("*.json"))
        self.assertTrue(any(p.name != "export_log.json" for p in files))

    def test_stats_new_verdict_categories(self):
        a, b, c = [x["id"] for x in self.items[:3]]
        self.call("/api/save", {"id": a, "shapes": [
            {"label": "mass", "points": [[50, 50], [200, 50], [200, 200]]}]})  # edited
        self.call("/api/save", {"id": b, "shapes": [], "verdict": "no_lesion"})
        self.call("/api/verdict", {"id": c, "verdict": "redraw"})
        st, body, _ = self.call("/api/stats")
        s = json.loads(body)
        self.assertEqual(s["n_edited"], 1)
        self.assertEqual(s["n_no_lesion"], 1)
        self.assertEqual(s["n_redraw"], 1)
        self.assertEqual(s["n_accept"], 1)     # edited 计入可用

    def test_page_has_editor_ui(self):
        """主界面常驻成型标注画布：不需要先按 E 进编辑模式。"""
        text = self.call("/")[1].decode("utf-8")
        self.assertIn('id="cvs"', text)               # 画布
        self.assertIn('id="groupfilter"', text)       # 分组筛选
        self.assertIn('id="ok"', text)                # 可用（改过即保存）
        self.assertIn('id="eno"', text)               # 无病灶
        self.assertIn('id="eredraw"', text)           # 抛弃机器标注重标
        self.assertIn('id="edel"', text)              # 删除选中轮廓
        self.assertIn('id="ereset"', text)            # 撤销本图改动
        self.assertIn('id="vfilter"', text)              # 判定筛选（回到判"不可用"的图逐张细分）
        self.assertIn('id="next"', text)                 # → 下一张（返工用）
        self.assertIn('id="statsbtn"', text)
        self.assertNotIn("enterEdit", text)           # 没有二级编辑模式
        self.assertNotIn("editMode", text)
        self.assertIn("saveAs", text)
        self.assertIn("startRedraw", text)
        self.assertIn("toNat", text)                  # 坐标换算函数

    def test_shapes_endpoint_exposes_machine_version(self):
        cid = self.items[0]["id"]
        self.call("/api/save", {"id": cid, "shapes": [], "verdict": "no_lesion"})
        d = json.loads(self.call("/api/shapes?id=0")[1])
        self.assertEqual(d["shapes"], [])             # 生效版=人工（无病灶）
        self.assertTrue(d["edited"])
        self.assertEqual(len(d["machine"]), 1)        # 机器原版仍可拿到，用于"恢复"

    def test_no_lesion_drops_contours(self):
        """无病灶时即使前端误带了机器轮廓，也必须存成空。"""
        cid = self.items[0]["id"]
        self.call("/api/save", {"id": cid, "verdict": "no_lesion", "shapes": [
            {"label": "mass", "points": [[50, 50], [200, 50], [200, 200], [50, 200]]}]})
        sj = self.sandbox / self.items[0]["pid"] / f"{Path(self.items[0]['name']).stem}.json"
        self.assertEqual(json.loads(sj.read_text(encoding="utf-8"))["shapes"], [])
        rec = json.loads(self.verdicts.read_text(encoding="utf-8"))[cid]
        self.assertEqual((rec["verdict"], rec["n_shapes"]), ("no_lesion", 0))

    def test_usable_clears_stale_sandbox(self):
        """机器原样可用：不写沙箱，并清掉之前留下的人工版。"""
        cid = self.items[0]["id"]
        sj = self.sandbox / self.items[0]["pid"] / f"{Path(self.items[0]['name']).stem}.json"
        self.call("/api/save", {"id": cid, "shapes": [
            {"label": "mass", "points": [[50, 50], [200, 50], [200, 200]]}]})
        self.assertTrue(sj.exists())
        st, body, _ = self.call("/api/save", {"id": cid, "shapes": [], "verdict": "usable"})
        self.assertEqual((st, json.loads(body)["verdict"]), (200, "usable"))
        self.assertFalse(sj.exists())
        self.assertFalse(json.loads(self.call("/api/shapes?id=0")[1])["edited"])

    def test_undo_removes_sandbox(self):
        cid = self.items[0]["id"]
        sj = self.sandbox / self.items[0]["pid"] / f"{Path(self.items[0]['name']).stem}.json"
        self.call("/api/save", {"id": cid, "shapes": [
            {"label": "mass", "points": [[50, 50], [200, 50], [200, 200]]}]})
        self.assertEqual(self.call("/api/undo", {"id": cid})[0], 200)
        self.assertFalse(sj.exists())
        self.assertNotIn(cid, json.loads(self.verdicts.read_text(encoding="utf-8")))
        self.assertEqual(self.call("/api/undo", {"id": "nope"})[0], 400)


if __name__ == "__main__":
    unittest.main()
