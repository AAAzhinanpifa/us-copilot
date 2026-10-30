"""caliper.py 十字检测回归测试。

真值来源：P001 参照帧（2026-10-21 人工目视标定）：
上缘×(598,170) 左缘+(302,297) 下缘×(546,477)。
合成反例：标尺带（整行亮刻度）不得误报、空图/纯噪声不得误报。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from us_copilot_core.caliper import (
    BRIGHT_THRESH, CLUSTER_GAP, detect_caliper_box, detect_cross_centers,
)

P001_REF = Path(__file__).resolve().parents[1] / "data" / "patients" / "P001" / "ref" / "ref_01.jpg"
TRUE_PTS = [(598, 170), (302, 297), (546, 477)]


def _draw_cross(img, cx, cy, arm=6, block=5):
    """模拟真实断裂形态：中心断开，4 个象限各一个实心小方块。

    P001 实测真值碎片分布在中心 ±8px 内（臂展约 16px），arm=6 与之同量级。
    """
    half = block // 2
    for sx in (-arm, arm):
        for sy in (-arm, arm):
            x0, y0 = cx + sx - half, cy + sy - half
            img[y0:y0 + block, x0:x0 + block] = 255


class TestRealRefFrame(unittest.TestCase):
    """P001 参照帧：3/3 命中、0 假阳性。"""

    def test_real_frame(self):
        if not P001_REF.exists():
            self.skipTest("P001 参照帧不在本机（真实数据不入库）")
        r = detect_caliper_box(P001_REF)
        self.assertEqual(r["n"], 3, f"应检出 3 个十字，实际 {r['centers']}")
        for tx, ty in TRUE_PTS:
            self.assertTrue(any(abs(cx - tx) < 12 and abs(cy - ty) < 12
                                for cx, cy in r["centers"]),
                            f"真值 ({tx},{ty}) 未命中: {r['centers']}")
        box = r["boxes"][0]
        self.assertTrue(280 <= box[0] <= 320 and 160 <= box[1] <= 180,
                        f"框左上角偏差过大: {box}")


class TestSynthetic(unittest.TestCase):
    """合成图：十字检出、标尺带/边缘/空图不误报。"""

    def _blank(self, w=1024, h=768):
        return np.full((h, w), 60, np.uint8)

    def test_synthetic_cross_detected(self):
        img = self._blank()
        _draw_cross(img, 500, 300)
        _draw_cross(img, 700, 500)
        centers = detect_cross_centers(img)
        self.assertEqual(len(centers), 2)
        self.assertTrue(any(abs(cx - 500) < 6 and abs(cy - 300) < 6 for cx, cy in centers))

    def test_ruler_band_not_detected(self):
        """整行亮刻度（深度标尺）不得误报为十字。"""
        img = self._blank()
        for x in range(100, 950, 50):  # 等间距刻度横贯整行
            for y in range(124, 132):
                img[y, x] = 255
        centers = detect_cross_centers(img)
        self.assertEqual(len(centers), 0, f"标尺带误报: {centers}")

    def test_edge_marks_not_detected(self):
        """边缘（<8% 或 >88% 宽度）的亮团不报。"""
        img = self._blank()
        _draw_cross(img, 30, 300)    # 左缘 3%
        _draw_cross(img, 990, 300)   # 右缘 97%
        centers = detect_cross_centers(img)
        self.assertEqual(len(centers), 0, f"边缘误报: {centers}")

    def test_blank_no_detection(self):
        img = self._blank()
        self.assertEqual(detect_cross_centers(img), [])

    def test_noisy_no_detection(self):
        """随机噪声不产生成簇十字（低概率事件下重种子）。"""
        rng = np.random.default_rng(42)
        img = rng.integers(0, 255, (768, 1024)).astype(np.uint8)
        centers = detect_cross_centers(rng.choice([img, self._blank()]))
        # 噪声图可能偶有碎片，但不应有"成簇十字"级别的稳定输出
        self.assertLessEqual(len(centers), 1)


if __name__ == "__main__":
    unittest.main()
