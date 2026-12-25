import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

from telegram_notify import TelegramNotifier, make_access_verifier


class TelegramAccessTests(unittest.TestCase):
    PASSWORD = "Test-only-password"

    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.token = "123:fake"
        self.verifier = make_access_verifier(self.PASSWORD)
        self.settings = {"token": self.token, "chat_id": "10", "enabled": True,
                         "access_verifier": self.verifier}
        self.cameras = {"a": SimpleNamespace(name="Road"), "b": SimpleNamespace(name="Yard")}
        self.notifier = self.make_notifier()

    def make_notifier(self):
        with patch("telegram_notify.threading.Thread"):
            return TelegramNotifier(self.path, self.settings, self.cameras, self.path / "preferences.json")

    def message(self, user, text, chat_type="private"):
        update = {"message": {"chat": {"id": user, "type": chat_type}, "from": {"id": user}, "text": text}}
        with patch.object(self.notifier, "_json_request") as request:
            self.notifier._handle_access_update(update, self.token, self.verifier)
        return request

    def click(self, user, action):
        update = {"callback_query": {"id": "tap", "data": action, "from": {"id": user},
                                     "message": {"chat": {"id": user, "type": "private"}, "message_id": 1}}}
        with patch.object(self.notifier, "_json_request") as request:
            self.notifier._handle_access_update(update, self.token, self.verifier)
        return request

    def test_login_menu_and_camera_selections(self):
        self.assertFalse(self.notifier._recipients(self.notifier.settings, "a"))
        self.assertNotIn("reply_markup", self.message(20, "/start").call_args.args[1])
        self.assertNotIn("reply_markup", self.message(20, "wrong password").call_args.args[1])
        self.assertFalse(self.message(20, self.PASSWORD, "group").called)
        self.assertNotIn("20", self.notifier._recipients(self.notifier.settings, "a"))
        unauthorized = self.click(20, "cam:all:")
        self.assertTrue(unauthorized.call_args.args[0].endswith("/answerCallbackQuery"))
        self.assertEqual(unauthorized.call_args.args[1]["show_alert"], "true")
        login = self.message(20, self.PASSWORD).call_args.args[1]
        self.assertIn("inline_keyboard", json.loads(login["reply_markup"]))
        self.assertFalse(self.notifier._recipients(self.notifier.settings, "a"))
        self.click(20, "cam:only:a")
        self.message(21, self.PASSWORD)
        self.click(21, "cam:only:b")
        self.notifier = self.make_notifier()
        self.assertEqual(self.notifier._recipients(self.notifier.settings, "a"), ["20"])
        self.assertEqual(self.notifier._recipients(self.notifier.settings, "b"), ["21"])
        self.message(20, "/logout")
        self.assertEqual(self.notifier._recipients(self.notifier.settings, "a"), [])
        self.assertNotIn(self.PASSWORD, self.notifier.preferences_path.read_text(encoding="utf-8"))

    def test_rotation_requires_login_again(self):
        self.message(10, self.PASSWORD)
        self.assertEqual(self.notifier._recipients(self.notifier.settings, "a"), ["10"])
        self.verifier = make_access_verifier("Replacement-password")
        self.notifier.configure({**self.settings, "access_verifier": self.verifier})
        self.assertFalse(self.notifier._recipients(self.notifier.settings, "a"))
        self.assertNotIn("reply_markup", self.message(10, self.PASSWORD).call_args.args[1])
        self.assertIn("reply_markup", self.message(10, "Replacement-password").call_args.args[1])
        self.assertEqual(self.notifier._recipients(self.notifier.settings, "a"), ["10"])

    def test_rate_limit_and_single_chat_compatibility(self):
        for _ in range(5):
            self.message(20, "bad")
        self.assertNotIn("reply_markup", self.message(20, self.PASSWORD).call_args.args[1])
        self.notifier.configure({**self.settings, "access_verifier": ""})
        self.assertEqual(self.notifier._recipients(self.notifier.settings, "a"), ["10"])

    def test_pending_alert_respects_logout_and_does_not_reach_new_users(self):
        for chat in (20, 21):
            self.message(chat, self.PASSWORD)
            self.click(chat, "cam:only:a")
        notifier = self.notifier
        notifier._enqueue(notifier.settings, "Road", "OTO", None, "2026-12-24T10:25:22", "scene.jpg", "a", "vehicle.jpg")
        self.message(20, "/logout")
        self.message(22, self.PASSWORD)
        self.click(22, "cam:only:a")
        delivered = threading.Event()
        with patch.object(notifier, "_send", side_effect=lambda *_: delivered.set()) as send:
            worker = threading.Thread(target=notifier._run)
            worker.start()
            try:
                self.assertTrue(delivered.wait(2))
            finally:
                notifier.close()
                worker.join(2)
            self.assertFalse(worker.is_alive())
            send.assert_called_once()
            self.assertEqual(send.call_args.args[0]["chat_id"], "21")
            self.assertEqual(send.call_args.args[-2:], ("scene.jpg", "vehicle.jpg"))

    def test_appearance_in_one_album_caption(self):
        self.notifier.configure({**self.settings, "access_verifier": "", "notify_vehicle": True, "notify_person": True})
        stamp = "2026-12-24T10:25:22"
        row = (1, stamp, "Ngoài Đường", "motorcycle", 1, .91, "scene.jpg")
        self.notifier.notify_passage(row, None, stamp, "a", "vehicle.jpg", {
            "vehicle_color": "Đen", "shirt_color": "Trắng", "helmet": "Có đội",
        })
        _, caption, snapshot, _, closeup, _ = self.notifier.jobs.get_nowait()
        self.assertEqual(caption.splitlines(), [
            "Camera: Ngoài Đường", "Loại Phương Tiện: XE MÁY", "Biển số xe: Chưa đọc được",
            "Thời gian: 10:25:22 · 24/12/2026", "Màu xe: Đen", "Màu áo người lái: Trắng",
            "Màu quần người lái: Chưa rõ", "Mũ bảo hiểm: Có đội",
        ])
        with patch.object(TelegramNotifier, "_upload_photos") as upload:
            self.notifier._album_request("http://unused", "10", caption, Path(snapshot), Path(closeup))
            _, fields, photos = upload.call_args.args
            before, after = json.loads(fields["media"])
            self.assertNotIn("caption", before)
            self.assertEqual(after["caption"], caption)
            self.assertEqual(photos, {"scene": Path("scene.jpg"), "closeup": Path("vehicle.jpg")})

        for kind, expected in (("person", ["Màu áo: Chưa rõ", "Màu quần: Chưa rõ"]),
                               ("car", ["Màu xe: Bạc"])):
            self.notifier.notify_passage((*row[:3], kind, *row[4:]), None, stamp, "a",
                                         appearance={"vehicle_color": "Bạc"} if kind == "car" else None)
            self.assertEqual(self.notifier.jobs.get_nowait()[1].splitlines()[4:], expected)

    def test_passage_caption_formats_plate_by_vehicle(self):
        self.notifier.configure({**self.settings, "access_verifier": "", "notify_vehicle": True})
        stamp = "2026-12-24T10:25:22"
        for kind, raw, formatted in (("car", "36k24820", "36K-24820"),
                                      ("motorcycle", "36D10121", "36D1-0121"),
                                      ("motorcycle", "36AM01216", "36AM-01216")):
            self.notifier.notify_passage((1, stamp, "Road", kind, 1, .91, "scene.jpg"),
                                         (1, stamp, "Road", raw, .9, "scene.jpg"), stamp, "a")
            self.assertIn(f"Biển số xe: {formatted}", self.notifier.jobs.get_nowait()[1].splitlines())

    def test_rejected_album_falls_back_to_full_scene(self):
        scene, closeup = self.path / "scene.jpg", self.path / "vehicle.jpg"
        for photo in (scene, closeup):
            photo.write_bytes(b"image")
        rejected = HTTPError("http://unused", 400, "Invalid image", {}, None)
        with (patch.object(self.notifier, "_album_request", side_effect=rejected),
              patch.object(self.notifier, "_photo_request") as single):
            self.notifier._send(self.settings, "Example", str(scene), str(closeup))
        self.assertEqual(single.call_args.args[-2:], ("Example", scene))
