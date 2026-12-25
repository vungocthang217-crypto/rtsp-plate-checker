import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from app import Analyzer, CameraConfig, Store
from appearance import HelmetDetector, estimate_appearance, rider_head


def example_frame():
    # Color bars are known ground truth for the region sampling tests.
    frame = np.full((320, 440, 3), (68, 102, 150), dtype=np.uint8)
    frame[82:138, 160:235] = (25, 30, 220)  # red shirt
    frame[147:195, 160:235] = (175, 95, 27)  # blue pants
    frame[210:250, 140:254] = (225, 225, 225)  # white motorcycle fairing
    return frame


class AppearanceTests(unittest.TestCase):
    rider = (150, 35, 250, 220)
    bike = (105, 140, 285, 280)

    def candidate(self, box=None, rider=None, frame=None):
        return {"frame": example_frame() if frame is None else frame, "time": 100., "rank": (True, 1),
                "box": box or self.bike, "rider": rider}

    def test_clothing_and_helmet_for_one_rider(self):
        candidate = self.candidate(rider=self.rider)
        head = rider_head(candidate["frame"], self.rider)
        self.assertIsNotNone(head)
        helmet = Mock()
        helmet.predict.return_value = ("Có đội", .94)
        attrs = estimate_appearance("motorcycle", [candidate], helmet, [head, head.copy()])
        self.assertEqual(attrs, {"shirt_color": "Đỏ", "pants_color": "Xanh dương", "helmet": "Có đội",
                                 "vehicle_color": "Trắng"})
        helmet.predict.side_effect = [("Có đội", .94), ("Không đội", .91)]
        self.assertNotIn("helmet", estimate_appearance("motorcycle", [candidate], helmet, [head, head.copy()]))
        helmet.predict.side_effect = [("Không đội", .95), ("Không đội", .91)]
        self.assertEqual(estimate_appearance("motorcycle", [candidate], helmet, [head, head.copy()])["helmet"],
                         "Không đội")

    def test_grayscale_and_missing_rider_are_not_guessed(self):
        frame = np.full((320, 440, 3), 170, dtype=np.uint8)
        plain = self.candidate(rider=self.rider, frame=frame)
        self.assertFalse(estimate_appearance("motorcycle", [plain]))
        self.assertFalse(estimate_appearance("motorcycle", [self.candidate()]))
        self.assertFalse(estimate_appearance("car", [self.candidate(frame=frame)]))

    def test_car_and_walking_person_output(self):
        person = estimate_appearance("person", [self.candidate(box=self.rider)])
        self.assertEqual(person, {"shirt_color": "Đỏ", "pants_color": "Xanh dương"})
        frame = example_frame()
        frame[120:212, 125:270] = (188, 188, 188)
        car = self.candidate(box=(95, 75, 315, 253), frame=frame)
        self.assertEqual(estimate_appearance("car", [car]), {"vehicle_color": "Xám/bạc"})

    def test_rider_link_is_conservative(self):
        bike = (105, 125, 285, 280)
        vehicles = [("motorcycle", .92, bike)]
        person = ("person", .92, self.rider)
        passenger = ("person", .81, (120, 40, 170, 215))
        self.assertEqual(Analyzer._bike_riders(vehicles, [*vehicles, person]), {bike: self.rider})
        self.assertFalse(Analyzer._bike_riders(vehicles, [*vehicles, person, passenger]))

    def test_persist_appearance_without_affecting_alert_row(self):
        with TemporaryDirectory() as tmp, patch("app.DB_FILE", Path(tmp) / "test.db"):
            store = Store()
            try:
                cam = CameraConfig("test", "Camera test", "")
                attrs = {"vehicle_color": "Trắng"}
                row = store.add_object(cam, "car", 1, .96, "test.jpg", appearance=attrs)
                self.assertEqual(len(row), 7)
                self.assertEqual(store.get_appearance(row[0]), ("car", attrs))
                row = store.add_object(cam, "person", 1, .96, "old.jpg")
                self.assertEqual(store.get_appearance(row[0]), ("person", None))
            finally:
                store.db.close()

    def test_onnx_model_inference_smoke(self):
        model = HelmetDetector(Path(__file__).resolve().parents[1] / "helmet-rider.onnx")
        patch_image = np.random.default_rng(0).integers(45, 165, size=(55, 48, 3), dtype=np.uint8)
        # A texture with no head must not turn into a helmet/no-helmet claim.
        self.assertIsNone(model.predict(patch_image))
