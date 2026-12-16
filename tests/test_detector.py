"""
Unit tests for visual post-filtering helpers in YOLOWorldDetector.
"""

import unittest
import numpy as np

from src.detector import is_tan_non_tomato_jar


class TestDetectorColorFilter(unittest.TestCase):

    def test_rejects_tan_jar_with_red_lid(self):
        # Synthetic jar: bright red cap on top 25%, tan peanut butter body below (BGR)
        img = np.zeros((200, 120, 3), dtype=np.uint8)
        img[10:55, 20:100] = (15, 20, 210)      # Red lid (BGR)
        img[55:190, 20:100] = (75, 135, 180)    # Tan/brown body (BGR)
        self.assertTrue(is_tan_non_tomato_jar(img, (20, 10, 100, 190)))

    def test_keeps_red_tomato_sauce_jar(self):
        # Synthetic tomato sauce jar: deep red sauce body below cap (BGR)
        img = np.zeros((200, 120, 3), dtype=np.uint8)
        img[10:55, 20:100] = (30, 160, 180)     # Gold/tan cap
        img[55:190, 20:100] = (15, 25, 190)     # Deep red sauce body (BGR)
        self.assertFalse(is_tan_non_tomato_jar(img, (20, 10, 100, 190)))


if __name__ == "__main__":
    unittest.main()
