import unittest
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app import Analyzer, CameraConfig
from plate_format import display_plate, normalize_vietnam_plate


class PlateFormatTests(unittest.TestCase):
    def test_car_and_motorcycle_formats(self):
        examples = (("36k248.20", "car", "36K-24820"), ("36K2482", "car", "36K-2482"),
                    ("36AM\n01216", "motorcycle", "36AM-01216"),
                    ("36D1-01216", "motorcycle", "36D1-01216"),
                    ("36d10121", "motorcycle", "36D1-0121"))
        for raw, kind, expected in examples:
            with self.subTest(raw=raw, kind=kind):
                self.assertEqual(display_plate(raw, kind), expected)
                self.assertEqual(normalize_vietnam_plate(raw, kind), expected.replace("-", ""))

    def test_type_resolves_ambiguous_four_digit_suffix(self):
        raw = "36D10121"
        self.assertEqual(display_plate(raw, "car"), "36D-10121")
        self.assertEqual(display_plate(raw, "motorcycle"), "36D1-0121")
        self.assertEqual(display_plate(raw), raw)
        self.assertEqual(display_plate("36D1-0121"), "36D1-0121")
        self.assertIsNone(normalize_vietnam_plate("36D1-0121", "car"))

    def test_does_not_replace_characters_or_pad_suffix(self):
        for value, kind in (("36AMO1216", "motorcycle"), ("36D1-121", "motorcycle"),
                            ("36AM01216", "car"), ("3EE10X", "car"), ("36K/2482", "car")):
            with self.subTest(value=value):
                self.assertIsNone(normalize_vietnam_plate(value, kind))
                self.assertIn(value, display_plate(value, kind))

    def test_wrong_type_ocr_is_flagged_without_storing_plate(self):
        events, store = Queue(), Mock()
        analyzer = Analyzer({}, {}, store, events)
        image = np.zeros((90, 130, 3), dtype=np.uint8)
        candidate = {"frame": image, "crop": image, "rank": (True, 1), "time": 100., "box": (5, 5, 120, 80)}
        event = {"type": "car", "candidates": [candidate], "confidence": .9,
                 "started_at": 100., "ended_at": 102., "box": candidate["box"], "direction": (1, 0)}
        analyzer.model = Mock()
        box = SimpleNamespace(x1=12, x2=60, y1=12, y2=40)
        analyzer.model.predict.return_value = [SimpleNamespace(detection=SimpleNamespace(bounding_box=box, confidence=.92),
                                                               ocr=SimpleNamespace(text="36AM-01216", confidence=.91))]
        with patch("app.save_snapshot", return_value="test.jpg"):
            analyzer._save_passage(CameraConfig("cam", "Cam", ""), event)
        store.add.assert_not_called()
        self.assertTrue(events.get_nowait()[-1])
