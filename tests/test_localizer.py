"""无提示定位器的纯函数测试；不依赖训练权重或真实患者数据。"""
import unittest

import cv2
import numpy as np

from us_copilot_core.localizer import boxes_from_mask


class TestBoxesFromMask(unittest.TestCase):
    def test_empty_mask_has_no_box(self):
        self.assertEqual(boxes_from_mask(np.zeros((100, 120), np.uint8)), [])

    def test_box_is_padded_and_bounded(self):
        m = np.zeros((100, 120), np.uint8)
        cv2.ellipse(m, (60, 50), (20, 10), 0, 0, 360, 255, -1)
        out = boxes_from_mask(m, score=0.8, pad=0.1, min_area=100)
        self.assertEqual(len(out), 1)
        x1, y1, x2, y2 = out[0]["box"]
        self.assertTrue((x1, y1) >= (0, 0))
        self.assertLessEqual(x2, 120)
        self.assertLessEqual(y2, 100)
        self.assertLess(x1, 40)
        self.assertGreater(x2, 80)
        self.assertEqual(out[0]["source"], "machine_box")

    def test_small_fragments_are_not_boxes(self):
        m = np.zeros((100, 100), np.uint8)
        m[10:12, 10:12] = 255
        self.assertEqual(boxes_from_mask(m, min_area=20), [])


if __name__ == "__main__":
    unittest.main()
