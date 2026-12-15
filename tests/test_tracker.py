"""
Unit tests for temporal voting state tracker
"""

import unittest
from src.tracker import ChecklistTracker


class TestChecklistTracker(unittest.TestCase):

    def setUp(self):
        self.targets = [
            {"name": "onion", "raw_text": "1 yellow onion"},
            {"name": "tomatoes", "raw_text": "1 can crushed tomatoes"}
        ]
        self.tracker = ChecklistTracker(self.targets, confirmation_threshold=3)

    def test_initial_state(self):
        summary = self.tracker.get_summary()
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["found"], 0)
        self.assertFalse(summary["is_complete"])

    def test_temporal_voting_confirmation(self):
        # Frame 1: detect onion
        newly = self.tracker.update(["onion"])
        self.assertEqual(len(newly), 0)
        self.assertFalse(self.tracker.items["onion"].found)
        self.assertEqual(self.tracker.items["onion"].consecutive_frames, 1)

        # Frame 2: detect onion
        newly = self.tracker.update(["onion"])
        self.assertEqual(len(newly), 0)
        self.assertFalse(self.tracker.items["onion"].found)
        self.assertEqual(self.tracker.items["onion"].consecutive_frames, 2)

        # Frame 3: detect onion -> reaches threshold of 3, spotted in view!
        newly = self.tracker.update(["onion"])
        self.assertIn("onion", newly)
        self.assertTrue(self.tracker.items["onion"].in_view)
        self.assertFalse(self.tracker.items["onion"].found)

        # Confirm to cart
        self.tracker.confirm_spotted_to_cart()
        self.assertTrue(self.tracker.items["onion"].found)

        # Test uncheck via toggle_item
        self.tracker.toggle_item(1)
        self.assertFalse(self.tracker.items["onion"].found)

    def test_decay_on_missed_frame(self):
        # Frame 1: hit
        self.tracker.update(["onion"])
        self.assertEqual(self.tracker.items["onion"].consecutive_frames, 1)

        # Frame 2: miss
        self.tracker.update([])
        self.assertEqual(self.tracker.items["onion"].consecutive_frames, 0)
        self.assertFalse(self.tracker.items["onion"].found)

    def test_shelf_alert_clears_promptly_after_long_view(self):
        # Even after 20 consecutive detections, hysteresis cap clears in_view within 4 misses
        for _ in range(20):
            self.tracker.update(["onion"])
        self.assertTrue(self.tracker.items["onion"].in_view)
        for _ in range(4):
            self.tracker.update([])
        self.assertFalse(self.tracker.items["onion"].in_view)

    def test_confirmed_cart_item_not_reannounced(self):
        # Reach spotted threshold and confirm into cart
        for _ in range(3):
            self.tracker.update(["onion"])
        self.assertEqual(self.tracker.confirm_spotted_to_cart(), ["onion"])
        self.assertTrue(self.tracker.items["onion"].found)
        self.assertFalse(self.tracker.items["onion"].in_view)

        # Leave view and re-enter view: should NOT trigger newly_spotted again
        self.tracker.update([])
        for _ in range(4):
            newly = self.tracker.update(["onion"])
            self.assertEqual(newly, [])
            self.assertFalse(self.tracker.items["onion"].in_view)

        # Unchecking restores shelf alerting
        self.tracker.toggle_item(1)
        self.assertFalse(self.tracker.items["onion"].found)
        for _ in range(2):
            self.assertEqual(self.tracker.update(["onion"]), [])
        self.assertEqual(self.tracker.update(["onion"]), ["onion"])

    def test_dont_need_skip_controls(self):
        # Skip item #1 ("onion") manually -> suppresses alerts and updates remaining
        self.tracker.toggle_skip_item(1)
        self.assertTrue(self.tracker.items["onion"].skipped)
        for _ in range(4):
            self.assertEqual(self.tracker.update(["onion"]), [])

        summary = self.tracker.get_summary()
        self.assertEqual(summary["skipped"], 1)
        self.assertEqual(summary["remaining"], 1)
        self.assertFalse(summary["is_complete"])

        # Spot item #2 ("tomatoes") and dismiss via skip_spotted() -> completes list
        for _ in range(3):
            self.tracker.update(["tomatoes"])
        self.assertEqual(self.tracker.skip_spotted(), ["tomatoes"])
        summary = self.tracker.get_summary()
        self.assertEqual(summary["skipped"], 2)
        self.assertEqual(summary["remaining"], 0)
        self.assertTrue(summary["is_complete"])

        # Unskip item #1 and verify pre-skip helper by name
        self.tracker.toggle_skip_item(1)
        self.assertFalse(self.tracker.items["onion"].skipped)
        self.assertEqual(self.tracker.mark_skipped_by_names(["onion"]), ["onion"])
        self.assertTrue(self.tracker.items["onion"].skipped)


if __name__ == "__main__":
    unittest.main()

