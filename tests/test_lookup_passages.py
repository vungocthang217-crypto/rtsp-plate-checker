import unittest
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import CameraConfig, Store
from dashboard import FlowChart


class LookupPassageTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with patch("app.DB_FILE", Path(directory.name) / "detections.db"):
            self.store = Store()
        self.addCleanup(self.store.db.close)
        self.camera = CameraConfig("road", "Road", "")
        self.started, self.ended = 1798096800.25, 1798096804.5

    def test_vehicle_and_plate_are_one_searchable_passage(self):
        photo = "truck.jpg"
        obj = self.store.add_object(self.camera, "truck", 1, .85, photo, self.started, self.ended)
        self.store.add(self.camera, "36C24911", .77, photo, self.started, self.ended)
        for category in ("all", "vehicle", "plate"):
            rows = self.store.search_events("36C24911", category)
            self.assertEqual(len(rows), 1)
            source, record_id, _, _, label, _, confidence, snapshot = rows[0]
            self.assertEqual((source, record_id, confidence, snapshot), ("passage", obj[0], .77, photo))
            self.assertIn("36C-24911", label)
            detail = self.store.get_event(source, record_id)
            self.assertEqual((detail[5], detail[8]), (label, photo))
            self.assertNotEqual(detail[9], detail[10])
        self.assertFalse(self.store.search_events(category="person"))

        self.assertEqual(self.store.search_events("36C-249.11", "vehicle")[0][1], obj[0])

    def test_motorcycle_old_entries_display_split_and_keep_leading_zero(self):
        for plate, formatted in (("36AM01216", "36AM-01216"), ("36D101216", "36D1-01216"),
                                 ("36D10121", "36D1-0121")):
            photo = plate + ".jpg"
            self.store.add_object(self.camera, "motorcycle", 1, .90, photo, self.started, self.ended)
            self.store.add(self.camera, plate, .80, photo, self.started, self.ended)
            rows = self.store.search_events(formatted, "vehicle")
            self.assertTrue(any(row[7] == photo and formatted in row[4] for row in rows))

    def test_distinct_snapshots_and_standalone_results_are_preserved(self):
        self.store.add_object(self.camera, "truck", 1, .85, "vehicle.jpg", self.started, self.ended)
        self.store.add(self.camera, "36C24911", .77, "ocr-only.jpg", self.started, self.ended)
        self.store.add_object(self.camera, "person", 1, .92, "person.jpg", self.started, self.ended)
        self.assertCountEqual([row[0] for row in self.store.search_events()], ["object", "object", "plate"])
        self.assertEqual(len(self.store.search_events(category="vehicle")), 1)
        self.assertEqual(len(self.store.search_events(category="person")), 1)
        self.assertEqual(len(self.store.search_events(category="plate")), 1)

    def test_legacy_event_without_tracking_times_still_groups(self):
        photo = "legacy.jpg"
        self.store.add_object(self.camera, "car", 1, .89, photo)
        self.store.add(self.camera, "36K24820", .92, photo)
        stamp = "2026-12-24T15:20:05"
        for table in ("object_events", "detections"):
            self.store.db.execute(f"UPDATE {table} SET started_at=NULL,ended_at=NULL,detected_at=?", (stamp,))
        rows = self.store.search_events()
        self.assertEqual([row[0] for row in rows], ["passage"])

    def test_hourly_chart_counts_vehicle_events_not_plate_records(self):
        first, second = date(2026, 12, 23), date(2026, 12, 24)
        start = datetime(2026, 12, 23, 10, 59, 57).timestamp()
        self.store.add_object(self.camera, "truck", 1, .85, "truck.jpg", start, start + 6)
        self.store.add(self.camera, "36C24911", .77, "truck.jpg", start, start + 6)
        self.store.add_object(self.camera, "person", 1, .95, "person.jpg", start, start + 6)
        other = datetime(2026, 12, 24, 10, 15).timestamp()
        self.store.add_object(self.camera, "motorcycle", 2, .96, "motorcycles.jpg", other, other + 3)
        legacy = self.store.add_object(self.camera, "car", 1, .91, "legacy.jpg")
        self.store.db.execute("UPDATE object_events SET started_at=NULL, detected_at=? WHERE id=?",
                              ("2026-12-24T15:20:05", legacy[0]))
        periods = ((first, first), (first, second), (first, first))
        data = self.store.dashboard_stats(periods)
        self.assertEqual((data["hourly"][10], data["hourly"][11], data["hourly"][15]), (3, 0, 1))
        self.assertEqual(data["vehicles"], 4)
        filtered = self.store.dashboard_stats(periods, ("motorcycle",))
        self.assertEqual(filtered["hourly"][10], 2)
        self.assertEqual(filtered["vehicles"], 2)
        self.assertFalse(any(self.store.dashboard_stats(periods, ())["hourly"]))


class ChartSelectionTests(unittest.TestCase):
    def test_click_selects_hour_and_draws_exact_count(self):
        chart = Mock(wraps=None)
        chart.winfo_width.return_value = 994
        chart.winfo_height.return_value = 210
        chart.bbox.return_value = (400, 50, 550, 70)
        chart.selected_hour = None
        chart.data = [0] * 24
        chart.data[10] = 12
        chart.draw.side_effect = lambda: FlowChart.draw(chart)
        FlowChart.select_hour(chart, SimpleNamespace(x=454))
        self.assertEqual(chart.selected_hour, 10)
        self.assertEqual(chart.create_text.call_args.kwargs["text"], "10:00–11:00  ·  12 xe")
        FlowChart.select_hour(chart, SimpleNamespace(x=974))
        self.assertEqual(chart.create_text.call_args.kwargs["text"], "23:00–24:00  ·  0 xe")
