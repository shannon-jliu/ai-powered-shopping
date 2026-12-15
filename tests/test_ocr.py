"""
Unit tests for packaging OCR text classification and matching.
"""

import time
import unittest
import numpy as np

from src.ocr import PackagingOCRClassifier, match_text_to_targets
from src.recipe_parser import get_visual_aliases


class TestPackagingOCR(unittest.TestCase):

    def setUp(self):
        self.targets = [
            ("mozzarella cheese", get_visual_aliases("mozzarella cheese")),
            ("crushed tomatoes", get_visual_aliases("crushed tomatoes")),
            ("spaghetti", get_visual_aliases("spaghetti")),
        ]

    def test_exact_and_fuzzy_label_matching(self):
        # Exact packaging text
        self.assertEqual(
            match_text_to_targets("SHREDDED MOZZARELLA CHEESE\nNET WT 8 OZ", self.targets),
            ["mozzarella cheese"],
        )
        # Minor OCR typo on long ingredient name
        self.assertEqual(
            match_text_to_targets("WHOLE MILK MOZZARELA", self.targets),
            ["mozzarella cheese"],
        )
        # Generic word "CHEESE" alone must not trigger mozzarella
        self.assertEqual(
            match_text_to_targets("SHARP CHEDDAR CHEESE", self.targets),
            [],
        )

    def test_async_ocr_worker(self):
        classifier = PackagingOCRClassifier(
            self.targets,
            interval_sec=0.0,
            runner=lambda _png: "ITALIAN CRUSHED TOMATOES 28 OZ",
        )
        try:
            dummy = np.zeros((120, 240, 3), dtype=np.uint8)
            classifier.submit_and_poll(dummy)
            matches = []
            for _ in range(20):
                matches, _ = classifier.submit_and_poll(dummy)
                if matches:
                    break
                time.sleep(0.02)
            self.assertIn("crushed tomatoes", matches)
        finally:
            classifier.close()


if __name__ == "__main__":
    unittest.main()
