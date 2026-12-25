from __future__ import annotations

import hashlib
import json
import queue
import secrets
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError

from appearance import FIELDS as APPEARANCE_FIELDS
from plate_format import display_plate

DEFAULTS = {
    "enabled": False,
    "token": "",
    "chat_id": "",
    "access_verifier": "",
    "notify_plate": True,
    "notify_vehicle": False,
    "notify_person": False,
}

LOGIN_WINDOW = 300
LOGIN_ATTEMPTS = 5


def make_access_verifier(password: str) -> str:
    salt = secrets.token_hex(16)
    return f"{salt}:{_password_digest(password, salt)}"


def _password_digest(password: str, salt: str) -> str:
    return hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt), n=2**14, r=8, p=1).hex()


def _matches_password(password: str, verifier: str) -> bool:
    salt, sep, expected = verifier.partition(":")
    if not sep or len(salt) != 32 or len(password) > 128:
        return False
    try:
        return secrets.compare_digest(_password_digest(password, salt), expected)
    except (TypeError, ValueError):
        return False


def _access_scope(verifier: str) -> str:
    return hashlib.sha256(verifier.encode("utf-8")).hexdigest()

OBJECT_LABELS = {
    "person": "Người", "bicycle": "XE ĐẠP",
    "motorcycle": "XE MÁY", "car": "OTO",
    "bus": "XE BUÝT", "truck": "XE TẢI",
}


def load_telegram_settings(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {**DEFAULTS, **{key: raw.get(key, value) for key, value in DEFAULTS.items()}}
    except (OSError, ValueError, TypeError):
        return DEFAULTS.copy()


def save_telegram_settings(path: Path, settings: dict) -> None:
    clean = {key: settings.get(key, value) for key, value in DEFAULTS.items()}
    path.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")


class TelegramNotifier:
    def __init__(self, root: Path, settings: dict, cameras: dict, preferences_path: Path) -> None:
        self.root = root
        self.settings = {**DEFAULTS, **settings}
        self.cameras = cameras
        self.preferences_path = preferences_path
        self.preferences_lock = threading.Lock()
        self.login_attempts: dict[str, tuple[float, int]] = {}
        try:
            value = json.loads(preferences_path.read_text(encoding="utf-8"))
            self.preferences = ({key: selection for key, selection in value.items() if isinstance(selection, dict)}
                                if isinstance(value, dict) else {})
        except (OSError, ValueError):
            self.preferences = {}
        self.jobs: queue.Queue = queue.Queue(maxsize=100)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="telegram-notifier")
        self.thread.start()
        threading.Thread(target=self._poll_menu, daemon=True, name="telegram-camera-menu").start()

    def configure(self, settings: dict) -> None:
        self.settings = {**DEFAULTS, **settings}

    @staticmethod
    def _destination(settings: dict) -> tuple[str, str]:
        return settings["token"].strip(), str(settings["chat_id"]).strip()

    @staticmethod
    def _preferences_key(destination: tuple[str, str]) -> str:
        token, chat_id = destination
        return f"{token.partition(':')[0]}:{chat_id}"

    def _allowed_camera(self, settings: dict, camera_id: str) -> bool:
        key = self._preferences_key(self._destination(settings))
        with self.preferences_lock:
            selection = self.preferences.get(key, {})
        if "include" in selection:
            return camera_id in selection["include"]
        return camera_id not in selection.get("exclude", [])

    def _update_preferences(self, key: str, selection: dict) -> None:
        # Caller holds preferences_lock.
        updated = {**self.preferences, key: selection}
        temporary = self.preferences_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.preferences_path)
        self.preferences = updated

    def _has_access(self, destination: tuple[str, str], verifier: str) -> bool:
        with self.preferences_lock:
            selection = self.preferences.get(self._preferences_key(destination), {})
            return selection.get("access") == _access_scope(verifier)

    def _set_access(self, destination: tuple[str, str], verifier: str, granted: bool) -> None:
        key = self._preferences_key(destination)
        with self.preferences_lock:
            selection = self.preferences.get(key, {}).copy()
            if granted:
                is_owner = destination[1] == self._destination(self.settings)[1]
                if not is_owner and key not in self.preferences:
                    selection = {"include": []}
                selection["access"] = _access_scope(verifier)
            else:
                selection.pop("access", None)
            self._update_preferences(key, selection)

    def _change_camera(self, destination: tuple[str, str], action: str, camera_id: str) -> None:
        key = self._preferences_key(destination)
        with self.preferences_lock:
            selection = self.preferences.get(key, {})
            access = selection.get("access")
            if action == "all":
                selection = {"exclude": []}
            elif action == "pause":
                selection = {"include": []}
            elif action == "only":
                selection = {"include": [camera_id]}
            elif "include" in selection:
                included = set(selection["include"])
                if action == "on":
                    included.add(camera_id)
                else:
                    included.discard(camera_id)
                selection = {"include": sorted(included)}
            elif action == "on":
                selection = {"exclude": sorted(set(selection.get("exclude", [])) - {camera_id})}
            else:
                selection = {"exclude": sorted(set(selection.get("exclude", [])) | {camera_id})}
            if access:
                selection["access"] = access
            self._update_preferences(key, selection)

    def _camera_menu(self, destination: tuple[str, str]) -> tuple[str, dict]:
        settings = {"token": destination[0], "chat_id": destination[1]}
        cameras = list(self.cameras.items())
        if not cameras:
            return "App chưa có camera.", {"inline_keyboard": []}

        selected = [(camera_id, camera.name) for camera_id, camera in cameras
                    if self._allowed_camera(settings, camera_id)]
        names = ", ".join(name for _, name in selected)
        if len(selected) == len(cameras):
            status = f"🔔 Đang nhận thông báo từ tất cả camera\n{names}"
        elif selected:
            status = f"🔔 Đang nhận thông báo từ {names}"
        else:
            status = "🔕 Đã tạm dừng thông báo từ tất cả camera"
        if not self.settings["enabled"]:
            status = f"🔕 Gửi Telegram đang tắt trong app.\nCamera đã chọn: {names or 'Chưa chọn'}"

        keyboard = []
        for camera_id, camera in cameras:
            prefix = "✓ Chỉ nhận" if len(selected) == 1 and selected[0][0] == camera_id else "Chỉ nhận"
            keyboard.append([{"text": f"{prefix} {camera.name}", "callback_data": f"cam:only:{camera_id}"}])
        keyboard.extend([
            [{"text": "Nhận từ tất cả camera", "callback_data": "cam:all:"}],
            [{"text": "Tạm dừng thông báo", "callback_data": "cam:pause:"}],
        ])
        text = f"{status}\n\nBạn muốn nhận thông báo từ camera nào?"
        return text, {"inline_keyboard": keyboard}

    def _handle_menu_update(self, update: dict, destination: tuple[str, str], chat: dict) -> None:
        token, _ = destination
        chat_id = chat["id"]
        callback = update.get("callback_query")
        message = callback.get("message", {}) if callback else update.get("message", {})
        if message.get("chat", {}).get("id") != chat_id:
            return
        if callback:
            parts = callback.get("data", "").split(":", 2)
            if len(parts) != 3 or parts[0] != "cam":
                return
            _, action, camera_id = parts
            answer = {"callback_query_id": callback["id"]}
            actor = callback["from"]["id"]
            try:
                allowed = actor == chat_id if chat.get("type") == "private" else (
                    self._json_request(self._api(token, "getChatMember"),
                                       {"chat_id": chat_id, "user_id": actor})["result"]["status"]
                    in ("creator", "administrator"))
            except (OSError, ValueError, KeyError):
                self._json_request(self._api(token, "answerCallbackQuery"), {
                    **answer, "text": "Không kiểm tra được quyền. Thử lại trong chat riêng với bot.",
                    "show_alert": "true",
                })
                return
            saved = False
            if not allowed:
                answer.update(text="Chỉ quản trị viên mới đổi được thông báo.", show_alert="true")
            elif action not in ("all", "pause") and (
                    camera_id not in self.cameras or action not in ("on", "off", "only")):
                answer.update(text="Camera đã thay đổi. Mở lại /camera.", show_alert="true")
            else:
                try:
                    self._change_camera(destination, action, camera_id)
                    saved = True
                    camera = self.cameras.get(camera_id)
                    if action == "only" and camera:
                        answer["text"] = f"Đã chọn {camera.name}"[:180]
                    elif action == "all":
                        answer["text"] = "Đã chọn tất cả camera"
                    elif action == "pause":
                        answer["text"] = "Đã tạm dừng thông báo"
                    else:
                        answer["text"] = "Đã cập nhật camera nhận thông báo"
                except OSError:
                    answer.update(text="Không lưu được cấu hình trên máy.", show_alert="true")
            try:
                self._json_request(self._api(token, "answerCallbackQuery"), answer)
            except (OSError, ValueError):
                if not saved:
                    raise
            if saved:
                menu_text, keyboard = self._camera_menu(destination)
                fields = {"chat_id": chat_id, "text": menu_text,
                          "reply_markup": json.dumps(keyboard, ensure_ascii=False)}
                if message.get("text") == menu_text and message.get("reply_markup") == keyboard:
                    return
                try:
                    self._json_request(self._api(token, "editMessageText"),
                                       {**fields, "message_id": message["message_id"]})
                except (OSError, ValueError):
                    self._json_request(self._api(token, "sendMessage"), fields)
        elif message.get("text", "").split(maxsplit=1)[:1]:
            command = message["text"].split(maxsplit=1)[0].partition("@")[0]
            if command in ("/camera", "/start"):
                menu_text, keyboard = self._camera_menu(destination)
                self._json_request(self._api(token, "sendMessage"), {
                    "chat_id": chat_id, "text": menu_text,
                    "reply_markup": json.dumps(keyboard, ensure_ascii=False),
                })

    def _handle_access_update(self, update: dict, token: str, verifier: str) -> None:
        callback = update.get("callback_query")
        message = callback.get("message", {}) if callback else update.get("message", {})
        chat = message.get("chat", {})
        actor = (callback or message).get("from", {})
        if chat.get("type") != "private" or not chat.get("id") or actor.get("id") != chat["id"]:
            return
        chat_id = str(chat["id"])
        destination = token, chat_id
        authorized = self._has_access(destination, verifier)
        if callback:
            if authorized:
                self._handle_menu_update(update, destination, chat)
            else:
                self._json_request(self._api(token, "answerCallbackQuery"), {
                    "callback_query_id": callback["id"],
                    "text": "Bạn chưa đăng nhập. Dùng /start trong chat riêng với bot.",
                    "show_alert": "true",
                })
            return

        text = message.get("text", "").strip()
        if not text:
            return

        def reply(text: str) -> None:
            self._json_request(self._api(token, "sendMessage"), {"chat_id": chat_id, "text": text})

        command = text.split(maxsplit=1)[0].partition("@")[0]
        if command == "/logout":
            if authorized:
                self._set_access(destination, verifier, False)
            reply("Đã thoát. Dùng /start để đăng nhập lại.")
        elif authorized:
            self._handle_menu_update(update, destination, chat)
        elif text.startswith("/"):
            reply("Nhập mật khẩu bằng một tin nhắn riêng cho bot để mở menu camera.")
        else:
            now = time.monotonic()
            self.login_attempts = {key: value for key, value in self.login_attempts.items()
                                   if now - value[0] < LOGIN_WINDOW}
            first_try, tries = self.login_attempts.get(chat_id, (now, 0))
            if tries >= LOGIN_ATTEMPTS:
                reply("Bạn đã thử quá nhiều lần. Vui lòng thử lại sau 5 phút.")
                return
            if not _matches_password(text, verifier):
                self.login_attempts[chat_id] = (first_try, tries + 1)
                reply("Mật khẩu không đúng. Hãy thử lại.")
                return
            # Do not enroll against credentials changed while the password was checked.
            if (self.settings["token"].strip(), self.settings["access_verifier"]) != (token, verifier):
                return
            self._set_access(destination, verifier, True)
            self.login_attempts.pop(chat_id, None)
            menu_text, keyboard = self._camera_menu(destination)
            self._json_request(self._api(token, "sendMessage"), {
                "chat_id": chat_id,
                "text": f"Đăng nhập thành công.\n\n{menu_text}",
                "reply_markup": json.dumps(keyboard, ensure_ascii=False),
            })

    def _poll_menu(self) -> None:
        active = None
        chat = None
        offset = 0
        while not self.stop_event.is_set():
            settings = self.settings
            destination = self._destination(settings)
            token, target = destination
            verifier = settings["access_verifier"]
            identity = (token, target, verifier)
            if not token or (not target and not verifier):
                self.stop_event.wait(2)
                continue
            if identity != active:
                if not active or active[0] != token:
                    offset = 0
                active, chat = identity, None
                self.login_attempts.clear()
            try:
                if not verifier and chat is None:
                    with_chat = self._json_request(self._api(token, "getChat"), {"chat_id": target})["result"]
                    scope = json.dumps({"type": "chat", "chat_id": with_chat["id"]})
                    commands = self._json_request(self._api(token, "getMyCommands"), {"scope": scope})["result"]
                    if not any(item["command"] == "camera" for item in commands):
                        commands.append({"command": "camera", "description": "Chọn camera nhận thông báo"})
                        self._json_request(self._api(token, "setMyCommands"),
                                           {"scope": scope, "commands": json.dumps(commands)})
                    chat = with_chat
                updates = self._json_request(self._api(token, "getUpdates"), {
                    "offset": offset, "timeout": 8,
                    "allowed_updates": json.dumps(["message", "callback_query"]),
                }, timeout=12)["result"]
                for update in updates:
                    current = self.settings
                    if (self.stop_event.is_set() or self._destination(current) != destination
                            or current["access_verifier"] != verifier):
                        break
                    offset = update["update_id"] + 1
                    try:
                        if verifier:
                            self._handle_access_update(update, token, verifier)
                        else:
                            self._handle_menu_update(update, destination, chat)
                    except (OSError, ValueError, KeyError):
                        continue
            except (OSError, ValueError, KeyError):
                self.stop_event.wait(8)

    @staticmethod
    def _api(token: str, method: str) -> str:
        return f"https://api.telegram.org/bot{token}/{method}"

    @staticmethod
    def _json_request(url: str, fields: dict | None = None, timeout: float = 15.0) -> dict:
        data = urllib.parse.urlencode(fields).encode("utf-8") if fields is not None else None
        request = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not result.get("ok"):
            raise ValueError(result.get("description", "Telegram từ chối yêu cầu"))
        return result

    @staticmethod
    def _photo_request(url: str, chat_id: str, caption: str, path: Path) -> dict:
        return TelegramNotifier._upload_photos(url, {"chat_id": chat_id, "caption": caption}, {"photo": path})

    @staticmethod
    def _album_request(url: str, chat_id: str, caption: str, scene: Path, closeup: Path) -> dict:
        # Telegram shows a shared album caption only when exactly one photo has one.
        media = [
            {"type": "photo", "media": "attach://scene"},
            {"type": "photo", "media": "attach://closeup", "caption": caption,
             "show_caption_above_media": False},
        ]
        return TelegramNotifier._upload_photos(url, {"chat_id": chat_id, "media": json.dumps(media, ensure_ascii=False)},
                                              {"scene": scene, "closeup": closeup})

    @staticmethod
    def _upload_photos(url: str, fields: dict, photos: dict[str, Path]) -> dict:
        boundary = "----RTSPPlateChecker" + secrets.token_hex(12)
        chunks = []
        for name, value in fields.items():
            chunks.append((f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").encode("utf-8"))
        for name, path in photos.items():
            chunks.append((f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{name}.jpg\"\r\n"
                           "Content-Type: image/jpeg\r\n\r\n").encode("utf-8"))
            chunks.extend((path.read_bytes(), b"\r\n"))
        chunks.append(f"--{boundary}--\r\n".encode("ascii"))
        request = urllib.request.Request(url, data=b"".join(chunks), method="POST",
                                         headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(request, timeout=20.0) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not result.get("ok"):
            raise ValueError(result.get("description", "Telegram từ chối tệp"))
        return result

    def test_async(self, callback: Callable[[bool, str], None]) -> None:
        settings = self.settings.copy()

        def work():
            try:
                token, chat_id = settings["token"].strip(), str(settings["chat_id"]).strip()
                if not token or not chat_id:
                    raise ValueError("Hãy nhập Bot Token và Chat ID.")
                me_data = self._json_request(self._api(token, "getMe"))
                self._json_request(self._api(token, "sendMessage"), {
                    "chat_id": chat_id,
                    "text": "✅ RTSP Plate Checker đã kết nối Telegram thành công.",
                })
                username = me_data.get("result", {}).get("username", "bot")
                callback(True, f"Đã kết nối @{username} và gửi tin thử.")
            except Exception as exc:
                callback(False, str(exc))

        threading.Thread(target=work, daemon=True, name="telegram-test").start()

    def notify_passage(self, object_row: tuple, plate_row: tuple | None, started_at: str,
                       camera_id: str, closeup: str | None = None, appearance: dict | None = None,
                       needs_review: bool = False) -> None:
        settings = self.settings.copy()
        _, _, camera, object_type, _, _, snapshot = object_row
        plate = plate_row[3] if plate_row is not None and settings["notify_plate"] else None
        enabled = settings["notify_person"] if object_type == "person" else settings["notify_vehicle"]
        if not enabled and not plate:
            return
        plate_text = None
        if not settings["notify_plate"]:
            plate_text = "Đã tắt hiển thị"
        elif plate:
            plate_text = display_plate(plate, object_type)
        elif needs_review:
            plate_text = "Cần kiểm tra"
        if object_type in ("person", "bicycle"):
            plate_text = "Không áp dụng"
        attributes = tuple(f"{label}: {(appearance or {}).get(key) or 'Chưa rõ'}"
                           for key, label in APPEARANCE_FIELDS.get(object_type, ()))
        self._enqueue(settings, camera, OBJECT_LABELS.get(object_type, "Chưa xác định"),
                      plate_text, started_at, snapshot, camera_id, closeup, attributes)

    def notify(self, kind: str, row: tuple, camera_id: str, closeup: str | None = None) -> None:
        if kind == "plate" and self.settings["notify_plate"]:
            _, stamp, camera, plate, _, snapshot = row
            self._enqueue(self.settings.copy(), camera, "Chưa xác định", display_plate(plate), stamp, snapshot, camera_id, closeup)

    def _enqueue(self, settings: dict, camera: str, vehicle_type: str, plate: str | None,
                 stamp: str, snapshot: str, camera_id: str, closeup: str | None = None,
                 attributes: tuple[str, ...] = ()) -> None:
        if not settings["enabled"] or not settings["token"]:
            return
        recipients = self._recipients(settings, camera_id)
        if not recipients:
            return
        observed = datetime.fromisoformat(stamp).strftime("%H:%M:%S · %d/%m/%Y")
        caption = (f"Camera: {' '.join(camera.split())[:120]}\n"
                   f"Loại Phương Tiện: {vehicle_type}\n"
                   f"Biển số xe: {plate or 'Chưa đọc được'}\n"
                   f"Thời gian: {observed}")
        if attributes:
            caption += "\n" + "\n".join(attributes)
        try:
            self.jobs.put_nowait((settings, caption, snapshot, camera_id, closeup, recipients))
        except queue.Full:
            # Dropping an alert is preferable to blocking camera analysis.
            pass

    def _recipients(self, settings: dict, camera_id: str) -> list[str]:
        token, target = self._destination(settings)
        verifier = settings["access_verifier"]
        if not verifier:
            return [target] if target and self._allowed_camera(settings, camera_id) else []

        prefix = f"{token.partition(':')[0]}:"
        scope = _access_scope(verifier)
        with self.preferences_lock:
            return [key[len(prefix):] for key, selection in self.preferences.items()
                    if key.startswith(prefix) and key[len(prefix):].isdigit()
                    and isinstance(selection, dict) and selection.get("access") == scope
                    and (camera_id in selection["include"] if "include" in selection
                         else camera_id not in selection.get("exclude", []))]

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                settings, caption, snapshot, camera_id, closeup, recipients = self.jobs.get(timeout=.5)
            except queue.Empty:
                continue
            for chat_id in recipients:
                current = self.settings
                if (not current["enabled"] or self._destination(current) != self._destination(settings)
                        or current["access_verifier"] != settings["access_verifier"]):
                    break
                if chat_id not in self._recipients(current, camera_id):
                    continue
                try:
                    self._send({**settings, "chat_id": chat_id}, caption, snapshot, closeup)
                except Exception:
                    # A blocked chat must not prevent delivery to other users.
                    continue

    def _send(self, settings: dict, caption: str, snapshot: str, closeup: str | None = None) -> None:
        token, chat_id = settings["token"].strip(), str(settings["chat_id"]).strip()
        path = Path(snapshot)
        if not path.is_absolute():
            path = self.root / path
        plate = self.root / closeup if closeup else None
        if path.is_file() and 0 < path.stat().st_size <= 10_000_000:
            if plate is not None and plate.is_file() and 0 < plate.stat().st_size <= 10_000_000:
                try:
                    self._album_request(self._api(token, "sendMediaGroup"), chat_id, caption, path, plate)
                    return
                except HTTPError as error:
                    if error.code not in (400, 413):
                        raise  # A timeout or ambiguous response must not create a duplicate notification.
            try:
                self._photo_request(self._api(token, "sendPhoto"), chat_id, caption, path)
                return
            except HTTPError as error:
                if error.code not in (400, 413):
                    raise
        self._json_request(self._api(token, "sendMessage"),
                           {"chat_id": chat_id, "text": f"{caption}\nẢnh sự kiện không gửi được."}, 20.0)

    def close(self) -> None:
        self.stop_event.set()
