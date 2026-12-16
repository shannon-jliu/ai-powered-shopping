"""
Unit tests for packaging OCR text classification and matching.
"""

import time
import unittest
import numpy as np

from src.ocr import PackagingOCRClassifier, find_contradicting_words, match_text_to_targets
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

    def test_pasta_sauce_jar_does_not_match_spaghetti(self):
        # "PASTA SAUCE" or "SPAGHETTI SAUCE" on a sauce jar must not trigger dry spaghetti
        self.assertEqual(
            match_text_to_targets("RAGU TRADITIONAL PASTA SAUCE", self.targets),
            [],
        )
        self.assertEqual(
            match_text_to_targets("CLASSIC SPAGHETTI SAUCE", self.targets),
            [],
        )
        # Actual marinara jar label maps to crushed tomatoes, not spaghetti
        self.assertEqual(
            match_text_to_targets("MARINARA PASTA SAUCE", self.targets),
            ["crushed tomatoes"],
        )
        # Dry spaghetti packaging still matches spaghetti
        self.assertEqual(
            match_text_to_targets("BARILLA THIN SPAGHETTI PASTA", self.targets),
            ["spaghetti"],
        )

    def test_contradicting_label_detection(self):
        self.assertEqual(
            find_contradicting_words("JIF CREAMY PEANUT BUTTER", ["crushed tomatoes", "spaghetti"]),
            ["butter", "creamy", "jif", "peanut"],
        )
        # If recipe actually requests butter, 'butter' is not contradicting
        self.assertEqual(
            find_contradicting_words("UNSALTED BUTTER", ["butter", "spaghetti"]),
            [],
        )

    def test_ocr_text_ttl_retains_label_across_blank_frame(self):
        outputs = iter(["CREAMY PEANUT BUTTER", ""])
        classifier = PackagingOCRClassifier(
            self.targets,
            interval_sec=0.0,
            text_ttl_sec=1.0,
            runner=lambda _png: next(outputs, ""),
        )
        try:
            dummy = np.zeros((120, 240, 3), dtype=np.uint8)
            for _ in range(15):
                classifier.submit_and_poll(dummy)
                time.sleep(0.02)
            _, snippet = classifier.submit_and_poll(dummy)
            self.assertIn("PEANUT", snippet)
        finally:
            classifier.close()


if __name__ == "__main__":
    unittest.main()
