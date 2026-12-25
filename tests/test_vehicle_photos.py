import unittest
from queue import Queue
from unittest.mock import Mock, patch

import numpy as np

from app import Analyzer, CameraConfig


class VehiclePhotoTests(unittest.TestCase):
    def test_motorcycle_closeup_keeps_vehicle_driver_and_passenger(self):
        frame = np.zeros((480, 600, 3), dtype=np.uint8)
        bike = (145, 240, 285, 385)
        driver = (158, 103, 238, 300)
        passenger = (215, 111, 302, 279)
        frame[103, 158] = (51, 0, 0)
        frame[111, 301] = (102, 0, 0)
        frame[384, 144:285] = (153, 0, 0)
        view = {"frame": frame, "box": bike, "rank": (True, 100), "riders": [driver, passenger]}
        scene, crop = Analyzer._event_view("motorcycle", [view], frame)
        self.assertIs(scene, frame)
        self.assertTrue({51, 102, 153} <= set(np.unique(crop[:, :, 0])))

    def test_prefers_uncut_frame_over_preferred_ocr_frame(self):
        clipped, clear = (np.zeros((480, 600, 3), dtype=np.uint8) for _ in range(2))
        first = {"frame": clipped, "box": (145, 100, 285, 270), "rank": (True, 100), "riders": [(145, 0, 240, 210)]}
        second = {"frame": clear, "box": (145, 170, 285, 315), "rank": (True, 80), "riders": [(145, 70, 240, 245)]}
        self.assertIs(Analyzer._event_view("motorcycle", [first, second], clipped)[0], clear)
        self.assertIsNone(Analyzer._event_view("motorcycle", [first], clipped)[1])

    def test_near_clear_frame_wins_even_when_ocr_preferred_distant_frame(self):
        far, near, blocked = (np.zeros((480, 600, 3), dtype=np.uint8) for _ in range(3))
        small = {"frame": far, "box": (145, 100, 205, 160), "rank": (True, 3600), "area": 3600, "clear": True}
        large = {"frame": near, "box": (145, 100, 285, 240), "rank": (True, 11000), "area": 19600, "clear": True}
        occluded = {"frame": blocked, "box": (145, 100, 395, 350), "rank": (True, 45000), "area": 62500, "clear": False}
        choices = [small, large, occluded]
        self.assertIs(Analyzer._event_view("car", choices, far)[0], near)
        shortlist = Analyzer._near_candidates(choices)
        self.assertEqual(len(shortlist), 1)
        self.assertIs(shortlist[0], large)

    def test_save_uses_near_image_but_keeps_plate_from_another_view(self):
        far, near = (np.zeros((480, 600, 3), dtype=np.uint8) for _ in range(2))
        small = {"frame": far, "box": (145, 100, 205, 160), "rank": (True, 3600), "area": 3600, "clear": True}
        large = {"frame": near, "box": (145, 100, 285, 240), "rank": (True, 11000), "area": 19600, "clear": True}
        event = {"type": "car", "candidates": [large, small], "confidence": .91, "started_at": 100.,
                 "ended_at": 103., "box": large["box"], "direction": (1, 0)}
        store, events = Mock(), Queue()
        analyzer = Analyzer({}, {}, store, events)
        with (patch.object(analyzer, "_read_best_plate", return_value=(("36K24820", .93, far), (far, far))),
              patch("app.estimate_appearance", return_value={"vehicle_color": "Trắng"}) as estimate,
              patch("app.save_snapshot", side_effect=["near.jpg", "crop.jpg"]) as save):
            analyzer._save_passage(CameraConfig("cam", "Test", ""), event)
        self.assertIs(save.call_args_list[0].args[2], near)
        self.assertIs(estimate.call_args.args[1][0], large)
        self.assertEqual(len(estimate.call_args.args[1]), 1)
        self.assertEqual(store.add.call_args.args[1:4], ("36K24820", .93, "near.jpg"))

    def test_car_and_motorcycle_are_separate_when_positions_overlap(self):
        camera = CameraConfig("cam", "Test", "")
        events, store = Queue(), Mock()
        analyzer = Analyzer({}, {camera.id: camera}, store, events)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for t, x in ((100., 70), (100.3, 90), (100.6, 120), (101., 160)):
            vehicle = [("car", .87, (x, 75, x+126, 254)), ("motorcycle", .94, (x+3, 77, x+119, 249))]
            detections = analyzer._without_riders(vehicle)
            self.assertCountEqual([detection[0] for detection in detections], ["car", "motorcycle"])
            analyzer._track_passages(camera.id, detections, frame, t)
        completed, _ = analyzer._track_passages(camera.id, [], frame, 107.)
        self.assertCountEqual([event["type"] for event in completed], ["car", "motorcycle"])
        for index, event in enumerate(completed):
            with patch("app.save_snapshot", return_value=f"photo-{index}.jpg"):
                analyzer._save_passage(camera, event, read_plate=False)
        self.assertEqual(store.add_object.call_count, 2)
        self.assertEqual(events.qsize(), 2)

    def test_overlap_dedup_does_not_drop_distinct_vehicle_types(self):
        analyzer = Analyzer({}, {}, Mock(), Queue())
        coords = (50, 50, 220, 220)
        analyzer.recent_vehicle_events["cam"].append((
            {"type": "motorcycle", "ended_at": 100., "box": coords, "direction": (1, 0)}, None,
        ))
        event = {"type": "car", "started_at": 101., "first_box": coords, "direction": (1, 0)}
        self.assertFalse(analyzer._duplicate_vehicle("cam", event, None))
        self.assertTrue(analyzer._duplicate_vehicle("cam", {**event, "type": "motorcycle"}, None))
