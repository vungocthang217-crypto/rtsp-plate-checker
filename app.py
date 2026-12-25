from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import queue
import sqlite3
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from tkinter import messagebox, filedialog
import tkinter as tk
from tkinter import ttk

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageTk
from fast_alpr import ALPR
from appearance import HelmetDetector, PoseDetector, estimate_appearance
from plate_format import compact_plate, display_plate, normalize_vietnam_plate

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "config.json"
DATA_SETTINGS_FILE = ROOT / "data-settings.json"
try:
    _configured_data_dir = json.loads(DATA_SETTINGS_FILE.read_text(encoding="utf-8")).get("data_dir", "")
except Exception:
    _configured_data_dir = ""
DATA_DIR = Path(_configured_data_dir).expanduser() if _configured_data_dir else ROOT
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_FILE = DATA_DIR / "detections.db"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
SNAPSHOT_DIR.mkdir(exist_ok=True)

JUNNDUNG_REPO = ROOT / "third_party" / "vietnam-license-plate-recognition"


class JunnDungPlateRecognizer:
    """Adapter for JunnDung/vietnam-license-plate-recognition.

    It exposes the small result surface already consumed by this application,
    while the detector and fine-tuned Vietnamese OCR remain in the vendored,
    AGPL-3.0 licensed repository.
    """
    def __init__(self) -> None:
        yolo_config = ROOT / ".ultralytics"
        yolo_config.mkdir(exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_config))
        module_path = JUNNDUNG_REPO / "recognition.py"
        if not module_path.exists():
            raise FileNotFoundError(f"Thiếu model JunnDung: {module_path}")
        spec = importlib.util.spec_from_file_location("junndung_plate_recognition", module_path)
        if spec is None or spec.loader is None:
            raise ImportError("Không thể nạp recognition.py của JunnDung")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # The current PyTorch build is CPU-only. This engine is invoked only on
        # the sharpest tracked vehicle crops, never continuously on every frame.
        self.engine = module.PlateEngine(device="cpu")

    def predict(self, image: np.ndarray) -> list[SimpleNamespace]:
        converted = []
        for item in self.engine.predict(image, confidence=.35):
            x1, y1, x2, y2 = item["bbox"]
            ocr_confidence = float(item.get("ocr_confidence", 0.0))
            converted.append(SimpleNamespace(
                detection=SimpleNamespace(
                    bounding_box=SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=float(item.get("detector_confidence", 0.0)),
                ),
                ocr=SimpleNamespace(
                    text=item.get("plate", ""),
                    confidence=[ocr_confidence],
                ),
                needs_review=bool(item.get("needs_review", False)),
            ))
        return converted


@dataclass
class CameraConfig:
    id: str
    name: str
    url: str
    enabled: bool = True
    analysis_url: str = ""
    boundary: list[float] | None = None
    capture_zone: list[list[float]] | None = None


class Store:
    OBJECT_LABELS = {"person": "Người", "bicycle": "Xe đạp", "car": "Ô tô", "motorcycle": "Xe máy",
                     "bus": "Xe buýt", "truck": "Xe tải"}
    # Both records of a passage point to the same scene image. Do not merge
    # distinct vehicles merely because they share a camera and a timestamp.
    PASSAGE_MATCH = ("o.object_type <> 'person' AND o.snapshot <> '' AND p.snapshot = o.snapshot "
                     "AND p.camera_id = o.camera_id "
                     "AND (p.started_at = o.started_at OR p.detected_at = o.detected_at)")

    def __init__(self) -> None:
        self.db = sqlite3.connect(DB_FILE, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS detections(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              detected_at TEXT NOT NULL,
              camera_id TEXT NOT NULL,
              camera_name TEXT NOT NULL,
              plate TEXT NOT NULL,
              confidence REAL NOT NULL,
              snapshot TEXT NOT NULL
            )
        """)
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_plate_time ON detections(plate, detected_at)")
        detection_columns = {row[1] for row in self.db.execute("PRAGMA table_info(detections)").fetchall()}
        if "started_at" not in detection_columns:
            self.db.execute("ALTER TABLE detections ADD COLUMN started_at TEXT")
        if "ended_at" not in detection_columns:
            self.db.execute("ALTER TABLE detections ADD COLUMN ended_at TEXT")
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS object_events(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              detected_at TEXT NOT NULL,
              camera_id TEXT NOT NULL,
              camera_name TEXT NOT NULL,
              object_type TEXT NOT NULL,
              object_count INTEGER NOT NULL DEFAULT 1,
              confidence REAL NOT NULL,
              snapshot TEXT NOT NULL
            )
        """)
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_object_time ON object_events(object_type, detected_at)")
        object_columns = {row[1] for row in self.db.execute("PRAGMA table_info(object_events)").fetchall()}
        if "started_at" not in object_columns:
            self.db.execute("ALTER TABLE object_events ADD COLUMN started_at TEXT")
        if "ended_at" not in object_columns:
            self.db.execute("ALTER TABLE object_events ADD COLUMN ended_at TEXT")
        if "appearance" not in object_columns:
            self.db.execute("ALTER TABLE object_events ADD COLUMN appearance TEXT")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_plate_photo ON detections(camera_id,snapshot)")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_object_photo ON object_events(camera_id,snapshot)")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_vehicle_passage_time "
                        "ON object_events(object_type,COALESCE(started_at,detected_at))")
        self.db.commit()

    def add(self, camera: CameraConfig, plate: str, confidence: float, snapshot: str,
            started_at: float | None = None, ended_at: float | None = None) -> tuple:
        now = datetime.now().isoformat(timespec="seconds")
        start_text = datetime.fromtimestamp(started_at).isoformat(timespec="milliseconds") if started_at else now
        end_text = datetime.fromtimestamp(ended_at).isoformat(timespec="milliseconds") if ended_at else now
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO detections(detected_at,camera_id,camera_name,plate,confidence,snapshot,started_at,ended_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (now, camera.id, camera.name, plate, confidence, snapshot, start_text, end_text),
            )
            self.db.commit()
            return (cur.lastrowid, now, camera.name, plate, confidence, snapshot)

    def recent(self, limit: int = 300) -> list[tuple]:
        with self.lock:
            return self.db.execute(
                "SELECT id,detected_at,camera_name,plate,confidence,snapshot FROM detections ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()

    def add_object(self, camera: CameraConfig, object_type: str, count: int,
                   confidence: float, snapshot: str, started_at: float | None = None,
                   ended_at: float | None = None, appearance: dict | None = None) -> tuple:
        now = datetime.now().isoformat(timespec="seconds")
        start_text = datetime.fromtimestamp(started_at).isoformat(timespec="milliseconds") if started_at else now
        end_text = datetime.fromtimestamp(ended_at).isoformat(timespec="milliseconds") if ended_at else now
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO object_events(detected_at,camera_id,camera_name,object_type,object_count,confidence,"
                "snapshot,started_at,ended_at,appearance) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (now, camera.id, camera.name, object_type, count, confidence, snapshot, start_text, end_text,
                 json.dumps(appearance, ensure_ascii=False) if appearance is not None else None),
            )
            self.db.commit()
            return (cur.lastrowid, now, camera.name, object_type, count, confidence, snapshot)

    def export_csv(self, path: str) -> None:
        with self.lock:
            rows = self.db.execute(
                "SELECT p.id,p.detected_at,p.camera_name,p.plate,p.confidence,p.snapshot,"
                f"(SELECT o.object_type FROM object_events o WHERE {self.PASSAGE_MATCH} ORDER BY o.id DESC LIMIT 1) "
                "FROM detections p ORDER BY p.id DESC LIMIT 1000000"
            ).fetchall()
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["ID", "Thời gian", "Camera", "Biển số", "Độ tin cậy", "Ảnh"])
            writer.writerows((rid, stamp, camera, display_plate(plate, kind), confidence, snapshot)
                             for rid, stamp, camera, plate, confidence, snapshot, kind in rows)

    def dashboard_stats(self, periods: tuple | None = None, vehicle_types: tuple | None = None) -> dict:
        today_date = date.today()
        today = today_date.isoformat()
        people_period, vehicle_period, plate_period = periods or ((today_date, today_date),) * 3

        def bounds(period):
            first, last = period
            until = (datetime.max.isoformat() if last == date.max else (last + timedelta(days=1)).isoformat())
            return first.isoformat(), until

        available = ("bicycle", "car", "motorcycle", "bus", "truck")
        vehicle_types = available if vehicle_types is None else tuple(
            item for item in available if item in vehicle_types)
        with self.lock:
            total = self.db.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
            today_count = self.db.execute(
                "SELECT COUNT(*) FROM detections WHERE detected_at LIKE ?", (today + "%",)
            ).fetchone()[0]
            unique_today = self.db.execute(
                "SELECT COUNT(DISTINCT plate) FROM detections WHERE detected_at LIKE ?", (today + "%",)
            ).fetchone()[0]
            warnings = self.db.execute(
                "SELECT COUNT(*) FROM detections WHERE confidence < 0.65 AND detected_at LIKE ?", (today + "%",)
            ).fetchone()[0]
            persons = self.db.execute(
                "SELECT COALESCE(SUM(object_count),0) FROM object_events "
                "WHERE object_type='person' AND detected_at>=? AND detected_at<?",
                bounds(people_period),
            ).fetchone()[0]
            hourly_rows = []
            if vehicle_types:
                placeholders = ",".join("?" for _ in vehicle_types)
                vehicle_time = "COALESCE(started_at,detected_at)"
                hourly_rows = self.db.execute(
                    f"SELECT CAST(substr({vehicle_time},12,2) AS INTEGER), SUM(object_count) FROM object_events "
                    f"WHERE object_type IN ({placeholders}) AND {vehicle_time}>=? AND {vehicle_time}<? GROUP BY 1",
                    (*vehicle_types, *bounds(vehicle_period)),
                ).fetchall()
            plate_count = self.db.execute(
                "SELECT COUNT(*) FROM detections WHERE detected_at>=? AND detected_at<?",
                bounds(plate_period),
            ).fetchone()[0]
        hourly = [0] * 24
        for hour, count in hourly_rows:
            if hour is not None and 0 <= hour < 24: hourly[hour] = count
        return {"total": total, "today": today_count, "unique": unique_today, "warnings": warnings,
                "persons": persons, "vehicles": sum(hourly), "plates": plate_count, "hourly": hourly}

    def search(self, query: str = "", limit: int = 500) -> list[tuple]:
        term = "%" + query.strip().upper() + "%"
        with self.lock:
            return self.db.execute(
                "SELECT id,detected_at,camera_name,plate,confidence,snapshot FROM detections "
                "WHERE upper(plate) LIKE ? OR upper(camera_name) LIKE ? ORDER BY id DESC LIMIT ?",
                (term, term, limit),
            ).fetchall()

    def search_events(self, query: str = "", category: str = "all", limit: int = 500) -> list[tuple]:
        """Return plate and object events in one UI-friendly shape.

        Shape: source, id, time, camera, label, count, confidence, snapshot.
        """
        term = query.strip().casefold()
        plate_term = compact_plate(query)

        def plate_matches(plate):
            return bool(plate and plate_term and plate_term in compact_plate(plate))

        rows = []
        object_filter = {"all": "1", "person": "o.object_type='person'",
                         "vehicle": "o.object_type<>'person'", "plate": "p.id IS NOT NULL"}
        with self.lock:
            objects = self.db.execute(
                "SELECT o.id,o.detected_at,o.camera_name,o.object_type,o.object_count,o.confidence,o.snapshot,"
                "p.plate,p.confidence FROM object_events o LEFT JOIN detections p ON p.id=("
                f"SELECT p.id FROM detections p WHERE {self.PASSAGE_MATCH} "
                "ORDER BY p.confidence DESC,p.id DESC LIMIT 1) "
                f"WHERE {object_filter.get(category, '0')} ORDER BY o.id DESC LIMIT ?", (limit,)
            ).fetchall()
            plates = self.db.execute(
                "SELECT p.id,p.detected_at,p.camera_name,p.plate,p.confidence,p.snapshot FROM detections p "
                f"WHERE NOT EXISTS (SELECT 1 FROM object_events o WHERE {self.PASSAGE_MATCH}) "
                "ORDER BY p.id DESC LIMIT ?", (limit,)
            ).fetchall() if category in ("all", "plate") else []
        for rid, stamp, camera, object_type, count, confidence, snapshot, plate, plate_conf in objects:
            label = self.OBJECT_LABELS.get(object_type, object_type)
            if not term or term in label.casefold() or term in camera.casefold() or plate_matches(plate):
                if plate is not None:
                    rows.append(("passage", rid, stamp, camera, f"{label}  •  {display_plate(plate, object_type)}",
                                 count, plate_conf, snapshot))
                else:
                    rows.append(("object", rid, stamp, camera, label, count, confidence, snapshot))
        for rid, stamp, camera, plate, confidence, snapshot in plates:
            if not term or plate_matches(plate) or term in camera.casefold():
                rows.append(("plate", rid, stamp, camera, display_plate(plate), 1, confidence, snapshot))
        rows.sort(key=lambda row: row[2], reverse=True)
        return rows[:limit]

    def get_event(self, source: str, record_id: int) -> tuple | None:
        with self.lock:
            if source in ("object", "passage"):
                row = self.db.execute(
                    "SELECT o.id,o.detected_at,o.camera_name,o.camera_id,o.object_type,o.object_count,o.confidence,o.snapshot,"
                    "COALESCE(o.started_at,o.detected_at),COALESCE(o.ended_at,o.detected_at),p.plate,p.confidence "
                    "FROM object_events o LEFT JOIN detections p ON p.id=("
                    f"SELECT p.id FROM detections p WHERE {self.PASSAGE_MATCH} "
                    "ORDER BY p.confidence DESC,p.id DESC LIMIT 1) WHERE o.id=?", (record_id,)
                ).fetchone()
                if not row:
                    return None
                rid, stamp, camera, camera_id, object_type, count, confidence, snapshot, started_at, ended_at, plate, plate_conf = row
                label = self.OBJECT_LABELS.get(object_type, object_type)
                if plate is not None:
                    return ("passage", rid, stamp, camera, camera_id, f"{label}  •  {display_plate(plate, object_type)}",
                            count, plate_conf, snapshot, started_at, ended_at)
                return ("object", rid, stamp, camera, camera_id, label, count, confidence, snapshot, started_at, ended_at)
            row = self.db.execute(
                "SELECT id,detected_at,camera_name,camera_id,plate,confidence,snapshot,"
                "COALESCE(started_at,detected_at),COALESCE(ended_at,detected_at) FROM detections WHERE id=?",
                (record_id,),
            ).fetchone()
            if not row:
                return None
            rid, stamp, camera, camera_id, plate, confidence, snapshot, started_at, ended_at = row
            return ("plate", rid, stamp, camera, camera_id, display_plate(plate), 1, confidence,
                    snapshot, started_at, ended_at)

    def get_appearance(self, record_id: int) -> tuple[str, dict | None]:
        with self.lock:
            row = self.db.execute("SELECT object_type,appearance FROM object_events WHERE id=?", (record_id,)).fetchone()
        if not row:
            return "", None
        object_type, stored = row
        try:
            result = json.loads(stored) if stored else None
        except (TypeError, ValueError):
            result = None
        return object_type, result if isinstance(result, dict) else None

    def get(self, record_id: int) -> tuple | None:
        with self.lock:
            return self.db.execute(
                "SELECT id,detected_at,camera_name,plate,confidence,snapshot FROM detections WHERE id=?",
                (record_id,),
            ).fetchone()


class CameraWorker:
    def __init__(self, config: CameraConfig, events: queue.Queue) -> None:
        self.config = config
        self.events = events
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.latest: np.ndarray | None = None
        self.annotated: np.ndarray | None = None
        self.frame_no = 0
        self.status = "Đang dừng"
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            # A quick Stop -> Start can arrive before VideoCapture.read() has
            # returned. Cancel the pending stop instead of silently ignoring
            # the user's request to resume/live-preview the camera.
            self.stop_event.clear()
            return
        self.stop_event.clear()
        with self.lock:
            # Do not paint an old frame while a fresh RTSP connection is being
            # established. The viewer will show its connecting state instead.
            self.latest = None
            self.annotated = None
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"camera-{self.config.id}")
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def get_frame(self, annotated: bool = False) -> tuple[np.ndarray | None, int]:
        with self.lock:
            frame = self.annotated if annotated and self.annotated is not None else self.latest
            return (None if frame is None else frame.copy(), self.frame_no)

    def set_annotated(self, frame: np.ndarray) -> None:
        with self.lock:
            self.annotated = frame.copy()

    def _set_status(self, text: str) -> None:
        self.status = text
        self.events.put(("camera_status", self.config.id, text))

    def _run(self) -> None:
        while not self.stop_event.is_set():
            self._set_status("Đang kết nối")
            source_url = self.config.analysis_url.strip() or self.config.url
            cap = cv2.VideoCapture(source_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                self._set_status("Mất kết nối - thử lại")
                cap.release()
                self.stop_event.wait(3)
                continue
            self._set_status("Trực tuyến")
            failures = 0
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 5:
                        break
                    time.sleep(0.1)
                    continue
                failures = 0
                with self.lock:
                    self.latest = frame
                    self.frame_no += 1
            cap.release()
            if not self.stop_event.is_set():
                self._set_status("Mất kết nối - thử lại")
                self.stop_event.wait(2)
        self._set_status("Đang dừng")


class ObjectDetector:
    """Small COCO detector running locally through ONNX Runtime/DirectML."""

    TARGETS = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    # Per-class thresholds are intentionally stricter than the old global 18%.
    # That value produced many road/vegetation false positives.
    THRESHOLDS = {"person": 0.50, "bicycle": 0.30, "motorcycle": 0.30, "car": 0.40,
                  "bus": 0.40, "truck": 0.40}

    def __init__(self, model_path: Path, providers: list[str]) -> None:
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.size = int(shape[-1]) if isinstance(shape[-1], int) else 640

    def predict(self, frame: np.ndarray, conf: float = 0.25) -> list[tuple]:
        height, width = frame.shape[:2]
        scale = min(self.size / width, self.size / height)
        new_w, new_h = int(round(width * scale)), int(round(height * scale))
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_x, pad_y = (self.size - new_w) // 2, (self.size - new_h) // 2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self.session.run(None, {self.input_name: blob})[0]
        predictions = np.squeeze(output).T
        scores_all = predictions[:, 4:]
        class_ids = np.argmax(scores_all, axis=1)
        scores = scores_all[np.arange(len(predictions)), class_ids]

        boxes, confidences, labels = [], [], []
        # Skip the thousands of low-score anchors before entering the Python loop.
        selected = np.flatnonzero(scores >= conf)
        for row, class_id, score in zip(predictions[selected], class_ids[selected], scores[selected]):
            class_id = int(class_id)
            score = float(score)
            if class_id not in self.TARGETS:
                continue
            label = self.TARGETS[class_id]
            if score < max(conf, self.THRESHOLDS[label]):
                continue
            cx, cy, bw, bh = map(float, row[:4])
            x1 = max(0, int((cx - bw / 2 - pad_x) / scale))
            y1 = max(0, int((cy - bh / 2 - pad_y) / scale))
            x2 = min(width - 1, int((cx + bw / 2 - pad_x) / scale))
            y2 = min(height - 1, int((cy + bh / 2 - pad_y) / scale))
            if x2 <= x1 or y2 <= y1:
                continue
            box_w, box_h = x2 - x1, y2 - y1
            area_ratio = (box_w * box_h) / float(width * height)
            min_area = 0.00030 if label == "person" else 0.00045
            if box_w < 12 or box_h < 18 or area_ratio < min_area:
                continue
            if label == "person" and box_h / max(box_w, 1) < 0.75:
                continue
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(score)
            labels.append(label)
        if not boxes:
            return []
        # NMS must be class-aware. Global NMS used to suppress a rider because
        # their person box overlaps the motorcycle box.
        keep = []
        for label in set(labels):
            indices = [i for i, value in enumerate(labels) if value == label]
            selected = cv2.dnn.NMSBoxes([boxes[i] for i in indices],
                                        [confidences[i] for i in indices],
                                        self.THRESHOLDS[label], 0.45)
            keep.extend(indices[int(i)] for i in np.array(selected).reshape(-1))
        return [(labels[int(i)], confidences[int(i)],
                 (boxes[int(i)][0], boxes[int(i)][1],
                  boxes[int(i)][0] + boxes[int(i)][2], boxes[int(i)][1] + boxes[int(i)][3]))
                for i in np.array(keep).reshape(-1)]


class Analyzer:
    def __init__(self, workers: dict[str, CameraWorker], cameras: dict[str, CameraConfig], store: Store,
                 events: queue.Queue) -> None:
        self.workers = workers
        self.cameras = cameras
        self.store = store
        self.events = events
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.last_frames: dict[str, int] = {}
        self.last_analysis_at: dict[str, float] = {}
        # Adaptive sampling: low load while the road is idle, then temporarily
        # increase FPS while an object is being tracked across the tripwire.
        self.idle_analysis_interval = 0.50
        self.tracking_analysis_interval = 0.25
        self.pending_passages = queue.Queue(maxsize=16)
        self.passage_save_lock = threading.Lock()
        self.votes: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=5))
        self.cooldown: dict[tuple[str, str], float] = {}
        self.object_tracks: dict[str, dict[int, dict]] = defaultdict(dict)
        self.capture_zones: dict[str, tuple] = {}
        self.recent_vehicle_events: dict[str, deque] = defaultdict(lambda: deque(maxlen=64))
        self.next_track_id = 1
        self.model: JunnDungPlateRecognizer | ALPR | None = None
        self.object_model: ObjectDetector | None = None
        self.helmet_model: HelmetDetector | None = None
        self.helmet_initialized = False
        self.pose_model: PoseDetector | None = None
        self.pose_initialized = False

    def start(self) -> None:
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True, name="plate-analyzer")
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def _run(self) -> None:
        try:
            self.events.put(("system_status", "Đang nạp model biển số Việt Nam JunnDung…"))
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            self.model = JunnDungPlateRecognizer()
            object_path = ROOT / "yolo11n.onnx"
            if object_path.exists():
                self.object_model = ObjectDetector(object_path, providers)
            self.events.put(("system_status", "YOLO11 DirectML + OCR biển số Việt Nam JunnDung"))
        except Exception as exc:
            self.events.put(("log", f"Model JunnDung lỗi: {exc}; dùng OCR dự phòng."))
            self.model = ALPR(detector_providers=providers, ocr_providers=providers)
            object_path = ROOT / "yolo11n.onnx"
            if object_path.exists():
                self.object_model = ObjectDetector(object_path, providers)
            self.events.put(("system_status", "DirectML + OCR dự phòng"))

        if self.object_model is not None:
            threading.Thread(target=self._process_passages, daemon=True, name="event-ocr").start()
        while not self.stop_event.is_set():
            did_work = False
            for camera_id, worker in list(self.workers.items()):
                if self.stop_event.is_set():
                    return
                frame, frame_no = worker.get_frame(False)
                if frame is None or frame_no == self.last_frames.get(camera_id):
                    continue
                now = time.monotonic()
                tracking = any(track["kind"] != "person" or track["person_confirmed"]
                               or track["seen"] - track["started_at"] < 2.5
                               for track in self.object_tracks.get(camera_id, {}).values())
                interval = self.tracking_analysis_interval if tracking else self.idle_analysis_interval
                if now - self.last_analysis_at.get(camera_id, 0.0) < interval:
                    continue
                self.last_frames[camera_id] = frame_no
                self.last_analysis_at[camera_id] = now
                did_work = True
                try:
                    self._analyze(camera_id, worker, frame)
                except Exception as exc:
                    self.events.put(("log", f"Lỗi nhận diện {self.cameras[camera_id].name}: {exc}"))
            if not did_work:
                self.stop_event.wait(0.07)

    def _analyze(self, camera_id: str, worker: CameraWorker, frame: np.ndarray) -> None:
        assert self.model is not None
        drawn = frame.copy()
        now = time.time()
        boundary = self.cameras[camera_id].boundary
        has_boundary = bool(boundary and len(boundary) == 4)
        if has_boundary:
            height, width = frame.shape[:2]
            x1, y1, x2, y2 = boundary
            p1, p2 = (int(x1 * width), int(y1 * height)), (int(x2 * width), int(y2 * height))
            cv2.line(drawn, p1, p2, (0, 80, 255), 4)
            cv2.putText(drawn, "RANH GIOI DEM", (p1[0], max(30, p1[1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 255), 2)
        if self.object_model is not None:
            detections = self.object_model.predict(frame)
            object_results = self._without_riders(detections)
            riders = self._people_on_bikes(object_results, detections)
            completed, visible = self._track_passages(camera_id, object_results, frame, now, riders)
            colors = {"person": (255, 190, 50), "bicycle": (255, 160, 60), "motorcycle": (220, 80, 255),
                      "car": (40, 220, 255), "bus": (60, 160, 255), "truck": (60, 160, 255)}
            names = {"person": "NGUOI", "bicycle": "XE DAP", "motorcycle": "XE MAY", "car": "O TO",
                     "bus": "XE BUYT", "truck": "XE TAI"}
            for object_type, confidence, (x1, y1, x2, y2) in visible:
                color = colors[object_type]
                cv2.rectangle(drawn, (x1, y1), (x2, y2), color, 2)
                cv2.putText(drawn, f"{names[object_type]} {confidence:.0%}",
                            (x1, max(24, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
            for crossing in sorted(completed, key=lambda event: event["started_at"]):
                camera = self.cameras[camera_id]
                try:
                    self.pending_passages.put_nowait((camera, crossing))
                except queue.Full:
                    # Preserve the event and skip OCR when the worker cannot keep up.
                    self._save_passage(camera, crossing, read_plate=False)

        # Full-frame OCR is only used when the object detector is unavailable.
        results = self.model.predict(frame) if self.object_model is None and not has_boundary else []
        for result in results:
            box = result.detection.bounding_box
            cv2.rectangle(drawn, (box.x1, box.y1), (box.x2, box.y2), (70, 220, 70), 2)
            plate = ""
            ocr_conf = 0.0
            if result.ocr:
                plate = normalize_vietnam_plate(result.ocr.text) or ""
                values = result.ocr.confidence
                ocr_conf = float(sum(values) / len(values)) if isinstance(values, list) and values else float(values or 0)
            confidence = min(float(result.detection.confidence), ocr_conf) if ocr_conf else float(result.detection.confidence)
            formatted = display_plate(plate) if plate else "BIEN SO"
            label = f"{formatted} {confidence:.0%}"
            cv2.putText(drawn, label, (box.x1, max(24, box.y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (70, 220, 70), 2)
            if len(plate) < 5 or ocr_conf < 0.45:
                continue
            key = (camera_id, plate)
            votes = self.votes[key]
            votes.append((now, confidence))
            while votes and now - votes[0][0] > 4:
                votes.popleft()
            if len(votes) >= 2 and now - self.cooldown.get(key, 0) >= 20:
                self.cooldown[key] = now
                avg_conf = sum(v[1] for v in votes) / len(votes)
                snapshot = save_snapshot(self.cameras[camera_id], plate, drawn)
                row = self.store.add(self.cameras[camera_id], plate, avg_conf, snapshot)
                self.events.put(("detection", row, camera_id, None))
                self.events.put(("log", f"Phát hiện {plate} tại {self.cameras[camera_id].name} ({avg_conf:.0%})"))
        worker.set_annotated(drawn)

    def _process_passages(self) -> None:
        while not self.stop_event.is_set():
            try:
                camera, event = self.pending_passages.get(timeout=.3)
            except queue.Empty:
                continue
            try:
                self._save_passage(camera, event)
            except Exception as exc:
                self.events.put(("log", f"Lỗi lưu sự kiện {camera.name}: {exc}"))

    def _save_passage(self, camera: CameraConfig, event: dict, read_plate: bool = True) -> None:
        object_type = event["type"]
        candidates = event["candidates"]
        near_candidates = self._near_candidates(candidates)
        scene = candidates[0]["frame"]
        reading = None
        if read_plate and object_type not in ("person", "bicycle"):
            try:
                reading, best_view = self._read_best_plate(candidates, object_type)
                if best_view is not None:
                    scene = best_view[0]
            except Exception as exc:
                self.events.put(("log", f"Lỗi đọc biển số {camera.name}: {exc}"))
        plate = reading[0] if reading else None
        needs_review = False
        if plate is not None and normalize_vietnam_plate(plate, object_type) is None:
            reading, plate, needs_review = None, None, True
        scene, vehicle = self._event_view(object_type, candidates, scene)
        with self.passage_save_lock:
            if object_type != "person" and self._duplicate_vehicle(camera.id, event, plate):
                return
        appearance = None
        if read_plate:
            try:
                has_person = object_type == "person" or (object_type == "motorcycle" and any(
                    item.get("rider") for item in near_candidates))
                if has_person and not self.pose_initialized:
                    self.pose_initialized = True
                    try:
                        self.pose_model = PoseDetector(ROOT / "person-pose.onnx")
                    except Exception as exc:
                        self.events.put(("log", f"Không nạp được mẫu tư thế: {exc}"))
                if object_type == "motorcycle" and not self.helmet_initialized and has_person and self.pose_model:
                    self.helmet_initialized = True
                    try:
                        self.helmet_model = HelmetDetector(ROOT / "helmet-rider.onnx")
                    except Exception as exc:
                        self.events.put(("log", f"Không nạp được mẫu nhận diện mũ: {exc}"))
                appearance = estimate_appearance(object_type, near_candidates, self.helmet_model, self.pose_model)
            except Exception as exc:
                self.events.put(("log", f"Không đọc được đặc điểm {camera.name}: {exc}"))
        with self.passage_save_lock:
            if object_type != "person" and self._duplicate_vehicle(camera.id, event, plate):
                return
            snapshot = save_snapshot(camera, f"TRACK_{object_type}", scene)
            row = self.store.add_object(camera, object_type, 1, event["confidence"], snapshot,
                                        event["started_at"], event["ended_at"], appearance)
            closeup_path = None
            if object_type != "person" and vehicle is not None:
                try:
                    closeup_path = save_snapshot(camera, "VEHICLE_CLOSEUP", vehicle)
                except OSError:
                    self.events.put(("log", "Không lưu được ảnh cận xe."))
            plate_row = None
            if reading:
                plate_row = self.store.add(camera, plate, reading[1], snapshot, event["started_at"], event["ended_at"])
            if object_type != "person":
                self.recent_vehicle_events[camera.id].append(
                    ({key: event[key] for key in ("type", "ended_at", "box", "direction")}, plate))
        started_at = datetime.fromtimestamp(event["started_at"]).isoformat(timespec="milliseconds")
        self.events.put(("track_detection", row, plate_row, started_at, camera.id, closeup_path, appearance, needs_review))

    @staticmethod
    def _box_overlap(first, second) -> float:
        x1, y1, x2, y2 = first
        a1, b1, a2, b2 = second
        intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
        union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
        return intersection / union if union else 0.

    def _duplicate_vehicle(self, camera_id: str, event: dict, plate: str | None) -> bool:
        for previous, old_plate in self.recent_vehicle_events[camera_id]:
            if self._vehicle_group(previous["type"]) != self._vehicle_group(event["type"]):
                continue
            gap = event["started_at"] - previous["ended_at"]
            if plate and old_plate:
                if plate == old_plate and -2 <= gap <= 12:
                    return True
                continue
            if 0 <= gap <= 2 and self._box_overlap(event["first_box"], previous["box"]) >= .55:
                # Two nearby tracks are merged only if they continue in the same direction.
                dx, dy = event["direction"]
                ox, oy = previous["direction"]
                if dx * ox + dy * oy > 0:
                    return True
        return False

    @staticmethod
    def _vehicle_group(kind: str) -> str:
        if kind in ("bicycle", "motorcycle"):
            return "two-wheel"
        if kind in ("car", "truck", "bus"):
            return "motor-vehicle"
        return kind

    @staticmethod
    def _capture_rank(candidate):
        return (candidate["rank"][0], candidate.get("clear", True), candidate["rank"][1])

    @classmethod
    def _near_candidates(cls, candidates):
        # Use the same near, usable evidence for the event photo and appearance.
        # Keep the entire shortlist available to OCR, since the plate may only
        # face the camera on an earlier frame.
        usable = [candidate for candidate in candidates if candidate["rank"][0]] or candidates
        clean = [candidate for candidate in usable if candidate.get("clear", True)]
        if clean:
            usable = clean
        nearest = max(candidate.get("area", 0) for candidate in usable)
        return [candidate for candidate in usable if candidate.get("area", nearest) >= .55 * nearest]

    @classmethod
    def _event_view(cls, kind, candidates, preferred_scene):
        """Keep OCR crops separate from the public full-vehicle photo."""
        views = []
        for candidate in candidates:
            frame = candidate["frame"]
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = candidate["box"]
            riders = candidate.get("riders") or (() if not candidate.get("rider") else (candidate["rider"],))
            if cls._vehicle_group(kind) == "two-wheel":
                if riders:
                    x1 = min(x1, *(r[0] for r in riders))
                    y1 = min(y1, *(r[1] for r in riders))
                    x2 = max(x2, *(r[2] for r in riders))
                    y2 = max(y2, *(r[3] for r in riders))
                else:
                    # Leave room above the bike even if the person detector missed the rider.
                    y1 -= round(.90 * (y2-y1))
            complete = candidate["rank"][0] and x1 > 2 and y1 > 2 and x2 < w-2 and y2 < h-2
            mx, my = max(10, round((x2-x1)*.17)), max(10, round((y2-y1)*.15))
            crop = frame[max(0,y1-my):min(h,y2+my), max(0,x1-mx):min(w,x2+mx)]
            if crop.size:
                rank = (complete, candidate.get("clear", True), candidate["rank"][1],
                        bool(riders), frame is preferred_scene)
                views.append((rank, frame, crop, candidate))
        if not views:
            return preferred_scene, None
        full = [view for view in views if view[0][0]]
        if full:
            near = {id(candidate) for candidate in cls._near_candidates([view[3] for view in full])}
            views = [view for view in full if id(view[3]) in near]
        rank, scene, crop, _ = max(views, key=lambda view: view[0])
        # A crop cannot recover pixels outside of the source frame. Use the scene instead.
        return scene, crop if rank[0] else None

    @staticmethod
    def _rider_matches(person, bike) -> bool:
        x1, y1, x2, y2 = person
        bx1, by1, bx2, by2 = bike
        center_x = (x1 + x2) / 2
        hip_y = y1 + (y2 - y1) * .65
        return (bx1 <= center_x <= bx2 and by1 - (by2 - by1) * .20 <= hip_y <= by2
                and y2 <= by2 + (by2 - by1) * .10)

    @classmethod
    def _people_on_bikes(cls, vehicles, detections):
        bikes = [box for kind, _, box in vehicles if cls._vehicle_group(kind) == "two-wheel"]
        linked = defaultdict(list)
        for kind, _, box in detections:
            if kind != "person":
                continue
            matches = [bike for bike in bikes if cls._rider_matches(box, bike)]
            if len(matches) == 1:
                linked[matches[0]].append(box)
        return linked

    @classmethod
    def _bike_riders(cls, vehicles, detections):
        # When multiple people could be the driver, leave clothing and helmet unknown.
        return {bike: boxes[0] for bike, boxes in cls._people_on_bikes(vehicles, detections).items() if len(boxes) == 1}

    @staticmethod
    def _without_riders(detections: list[tuple]) -> list[tuple]:
        """Collapse overlapping vehicle labels and suppress matched riders."""
        vehicles = []
        for detection in sorted(detections, key=lambda item: item[1], reverse=True):
            kind, _, (x1, y1, x2, y2) = detection
            if kind == "person":
                continue
            area = (x2 - x1) * (y2 - y1)
            for previous_kind, _, (vx1, vy1, vx2, vy2) in vehicles:
                if Analyzer._vehicle_group(previous_kind) != Analyzer._vehicle_group(kind):
                    continue
                overlap = max(0, min(x2, vx2) - max(x1, vx1)) * max(0, min(y2, vy2) - max(y1, vy1))
                union = area + (vx2 - vx1) * (vy2 - vy1) - overlap
                if overlap > .7 * union:
                    break
            else:
                vehicles.append(detection)
        bikes = [box for kind, _, box in vehicles if kind in ("bicycle", "motorcycle")]
        result = vehicles.copy()
        for detection in detections:
            kind, _, box = detection
            if kind != "person":
                continue
            if any(Analyzer._rider_matches(box, bike) for bike in bikes):
                continue
            result.append(detection)
        return result

    def _track_passages(self, camera_id: str, detections: list[tuple],
                        frame: np.ndarray, now: float, riders: dict | None = None) -> tuple[list[dict], list[tuple]]:
        """Return finished events and detections ready to show in the preview."""
        boundary = self.cameras[camera_id].boundary or []
        has_boundary = len(boundary) == 4
        ax, ay, bx, by = boundary if has_boundary else (0., 0., 0., 0.)
        height, width = frame.shape[:2]
        tracks = self.object_tracks[camera_id]
        zone_points = tuple(tuple(point) for point in (self.cameras[camera_id].capture_zone or []))
        if zone_points != self.capture_zones.get(camera_id, ()):
            # Discard candidate photos taken under the previous capture zone.
            for track in tracks.values():
                if track["kind"] == "vehicle":
                    track["candidates"].clear()
                    track.pop("late_complete_view", None)
            self.capture_zones[camera_id] = zone_points
        zone = np.asarray(zone_points, dtype=np.float32) if len(zone_points) == 4 else None

        def side(point: tuple[float, float]) -> float:
            px, py = point
            return (bx - ax) * (py - ay) - (by - ay) * (px - ax)

        def projection(point: tuple[float, float]) -> float:
            px, py = point
            length2 = (bx - ax) ** 2 + (by - ay) ** 2
            return 0.0 if length2 == 0 else ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / length2

        used: set[int] = set()
        crossed: list[dict] = []
        visible: list[tuple] = []
        nearby_vehicles = [box for kind, _, box in detections if kind != "person"]
        # Retain tracks through brief detection gaps and label changes.
        for track_id in [tid for tid, track in tracks.items() if now - track["seen"] >
                         (5.0 if track["kind"] == "vehicle" else 4.0)]:
            track = tracks.pop(track_id)
            if track["counted"] and track["candidates"]:
                candidates = list(track["candidates"])
                late_view = track.get("late_complete_view")
                if late_view and late_view["time"] - max(p["time"] for p in candidates) >= .9:
                    candidates = candidates[:3] + [late_view]
                crossed.append({"type": track["type"], "confidence": track["confidence"],
                                "box": track["box"], "started_at": track["started_at"],
                                "ended_at": track["seen"], "candidates": candidates,
                                "first_box": track["first_box"],
                                "direction": (track["center"][0] * width - track["origin"][0],
                                              track["center"][1] * height - track["origin"][1])})

        def add_candidate(track: dict, box: tuple) -> None:
            x1, y1, x2, y2 = box
            if zone is not None and track["kind"] == "vehicle":
                # The bottom center approximates where the vehicle touches the road.
                foot = ((x1 + x2) / (2 * width), y2 / height)
                if cv2.pointPolygonTest(zone, foot, False) < 0:
                    return
            margin_x, margin_y = int((x2 - x1) * .12), int((y2 - y1) * .12)
            x1, y1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
            x2, y2 = min(width, x2 + margin_x), min(height, y2 + margin_y)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return
            # Bound the work on large source frames. Measure the object itself,
            # not the added padding where road texture can look artificially sharp.
            bx1, by1, bx2, by2 = box
            side_x, side_y = (bx2-bx1)//8, (by2-by1)//8
            probe = frame[by1+side_y:by2-side_y, bx1+side_x:bx2-side_x]
            if probe.size == 0:
                return
            scale = min(1., 256 / max(probe.shape[:2]))
            if scale < 1.:
                probe = cv2.resize(probe, (max(1, round(probe.shape[1]*scale)), max(1, round(probe.shape[0]*scale))),
                                   interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(probe, cv2.COLOR_BGR2GRAY)
            detail = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            area = (box[2] - box[0]) * (box[3] - box[1])
            overlap = 0. if track["kind"] != "vehicle" else max((
                max(0, min(bx2, other[2])-max(bx1, other[0])) * max(0, min(by2, other[3])-max(by1, other[1])) / area
                for other in nearby_vehicles if other != box), default=0.)
            edge_x, edge_y = max(2, width // 200), max(2, height // 200)
            clipped = (box[0] <= edge_x or box[1] <= edge_y
                       or box[2] >= width - edge_x or box[3] >= height - edge_y)
            exposure = np.count_nonzero((gray > 24) & (gray < 246)) / gray.size
            score = area * (.42 + .58 * min(detail / 135., 1.)) * (.55 + .45 * exposure)
            # A large vehicle entering the frame can hide its plate beyond the edge.
            # A complete view always ranks higher than a clipped one.
            rank = (not clipped, score)
            limit = {"person": 3, "bicycle": 1}.get(track["type"], 4)
            people = tuple(riders.get(box, ())) if riders else ()
            candidate = {"rank": rank, "crop": crop, "frame": frame, "time": now, "box": box, "ocr_origin": (x1, y1),
                         "rider": people[0] if len(people) == 1 else None, "riders": people, "area": area,
                         "clear": overlap < .30 and exposure >= .40 and detail >= 18.}
            if not clipped and candidate["clear"] and track["type"] in ("truck", "bus"):
                track["late_complete_view"] = candidate
            capture_rank = self._capture_rank(candidate)
            # Spread OCR samples over the passage instead of taking a burst
            # of near-identical views of the side of a long vehicle.
            time_gap = .32 if track["type"] in ("person", "motorcycle") else .9
            for index, old in enumerate(track["candidates"]):
                if now - old["time"] < time_gap and self._box_overlap(box, old["box"]) > .65:
                    if capture_rank <= self._capture_rank(old):
                        return
                    track["candidates"].pop(index)
                    break
            if len(track["candidates"]) >= limit and capture_rank <= self._capture_rank(track["candidates"][-1]):
                return
            track["candidates"].append(candidate)
            track["candidates"] = sorted(track["candidates"], key=self._capture_rank, reverse=True)[:limit]
        for object_type, confidence, box in sorted(detections, key=lambda item: item[1], reverse=True):
            x1, y1, x2, y2 = box
            point = ((x1 + x2) / 2, (y1 + y2) / 2)
            center = (point[0] / width, point[1] / height)
            track_kind = "person" if object_type == "person" else "vehicle"
            candidates = []
            for track_id, track in tracks.items():
                if track_id in used or self._vehicle_group(track["type"]) != self._vehicle_group(object_type):
                    continue
                elapsed_since_seen = now - track["seen"]
                gap = min(elapsed_since_seen, 3.0)
                previous_x, previous_y = track["center"]
                velocity_x, velocity_y = track["velocity"]
                predicted = (previous_x + velocity_x * gap, previous_y + velocity_y * gap)
                distance = min(math.dist(center, predicted),
                               math.dist(center, track["center"]) + .015 * min(elapsed_since_seen, 3.))
                overlap = self._box_overlap(box, track["box"])
                if distance < .17 or overlap >= .25:
                    candidates.append((distance - .08 * overlap, track_id))
            current_side = side(center)
            if candidates:
                _, track_id = min(candidates)
                track = tracks[track_id]
                previous_side = track["side"]
                did_cross = (previous_side * current_side < 0 and abs(previous_side) > 0.002 and
                             abs(current_side) > 0.002 and -0.08 <= projection(center) <= 1.08)
                track["type_scores"][object_type] += confidence
                stable_type = max(track["type_scores"], key=track["type_scores"].get)
                elapsed = max(now - track["seen"], .1)
                velocity = tuple((value - old) / elapsed for value, old in zip(center, track["center"]))
                track.update(center=center, velocity=velocity, seen=now, hits=track["hits"] + 1,
                             type=stable_type, confidence=max(track["confidence"], confidence), box=box)
                if abs(current_side) > .002:
                    track["side"] = current_side
                displacement = math.dist(point, track["origin"])
                moving = displacement >= max(9, .12 * max(x2 - x1, y2 - y1))
                track["crossed_line"] |= did_cross
                if track_kind == "person" and not track["person_confirmed"]:
                    step = math.dist(point, track["motion_anchor"])
                    if step >= max(5, .06 * (y2 - y1)):
                        track["motion_anchor"] = point
                        track["motion_steps"] += 1
                        track["motion_length"] += step
                        # A swinging garment can travel a few pixels and back.
                        # Require two steps and appreciable net displacement.
                        track["person_confirmed"] = (
                            track["motion_steps"] >= 2
                            and displacement >= max(14, .22 * (y2 - y1))
                            and displacement >= .65 * track["motion_length"]
                        )
                if track_kind != "person" or track["person_confirmed"]:
                    visible.append((stable_type, confidence, box))
                    add_candidate(track, box)
                qualifies = track["crossed_line"] if has_boundary else moving
                if track_kind == "person":
                    qualifies = track["person_confirmed"] and (not has_boundary or track["crossed_line"])
                if qualifies:
                    track["counted"] = True
                used.add(track_id)
            else:
                track_id = self.next_track_id
                self.next_track_id += 1
                tracks[track_id] = {"type": object_type, "center": center, "side": current_side,
                                    "kind": track_kind, "velocity": (0., 0.),
                                    "origin": point, "motion_anchor": point, "motion_steps": 0,
                                    "motion_length": 0., "person_confirmed": False, "crossed_line": False,
                                    "type_scores": defaultdict(float, {object_type: confidence}),
                                    "seen": now, "started_at": now, "hits": 1, "counted": False,
                                    "confidence": confidence, "box": box, "first_box": box, "candidates": []}
                if track_kind != "person":
                    visible.append((object_type, confidence, box))
                    add_candidate(tracks[track_id], box)
                used.add(track_id)
        return crossed, visible

    @staticmethod
    def _plate_detail(frame: np.ndarray, box) -> float | None:
        height, width = frame.shape[:2]
        x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
        x2, y2 = min(width, int(box.x2)), min(height, int(box.y2))
        if x2 - x1 < 10 or y2 - y1 < 8:
            return None
        plate = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        detail = min(float(cv2.Laplacian(gray, cv2.CV_32F).var()) / 150., 1.)
        return plate.shape[0] * plate.shape[1] * (.5 + .5 * detail)

    def _read_best_plate(self, candidates: list[dict], object_type: str | None = None) -> tuple[
            tuple[str, float, np.ndarray] | None, tuple[np.ndarray, np.ndarray] | None]:
        """Run ALPR only on the sharpest vehicle crops collected before crossing."""
        assert self.model is not None
        observations: dict[str, list[tuple]] = defaultdict(list)
        review = None
        best_crop = None
        best_crop_rank = (False, 0.)
        for candidate in candidates:
            crop = candidate["crop"]
            height, width = crop.shape[:2]
            if height < 32 or width < 48:
                continue
            frame_votes = {}
            complete = candidate["rank"][0]
            for result in self.model.predict(crop):
                box = result.detection.bounding_box
                if "ocr_origin" in candidate:
                    ox, oy = candidate["ocr_origin"]
                    bx1, by1, bx2, by2 = candidate["box"]
                    cx, cy = ox + (box.x1 + box.x2) / 2, oy + (box.y1 + box.y2) / 2
                    if not (bx1 <= cx <= bx2 and by1 <= cy <= by2):
                        continue  # Do not take a neighboring vehicle's plate from the crop padding.
                sharpness = self._plate_detail(crop, box)
                if sharpness is None:
                    continue
                detector_conf = float(result.detection.confidence)
                crop_rank = (complete, detector_conf * sharpness)
                if detector_conf >= .35 and crop_rank > best_crop_rank:
                    best_crop = (candidate["frame"], crop)
                    best_crop_rank = crop_rank
                if not result.ocr:
                    continue
                raw_plate = result.ocr.text
                plate = normalize_vietnam_plate(raw_plate, object_type)
                values = result.ocr.confidence
                ocr_conf = float(sum(values) / len(values)) if isinstance(values, list) and values else float(values or 0)
                confidence = min(detector_conf, ocr_conf) if ocr_conf else 0.0
                if ocr_conf < .40:
                    continue
                x1, y1 = max(0, box.x1), max(0, box.y1)
                x2, y2 = min(width, box.x2), min(height, box.y2)
                if x2 - x1 < 22 or y2 - y1 < 12:
                    continue
                rank = (complete, confidence * sharpness)
                if not plate:
                    if object_type and confidence >= .65 and 6 <= len(compact_plate(raw_plate)) <= 10:
                        if review is None or rank > review[0]:
                            review = (rank, raw_plate, confidence, candidate["frame"], crop)
                    continue
                if plate not in frame_votes or rank > frame_votes[plate][1]:
                    frame_votes[plate] = (confidence, rank, candidate["frame"], crop)
            for plate, vote in frame_votes.items():
                observations[plate].append(vote)
        if not observations:
            if review is not None:
                _, raw_plate, confidence, full_frame, photo = review
                return (raw_plate, confidence, full_frame), (full_frame, photo)
            return None, best_crop
        ranked = sorted(observations.items(), key=lambda item: (len(item[1]), sum(x[0] for x in item[1])), reverse=True)
        plate, votes = ranked[0]
        best_confidence = max(item[0] for item in votes)
        # Require agreement from two different tracked frames, unless one result is
        # exceptionally clear. This prevents random strings such as 3EE10X.
        if len(votes) < 2 and best_confidence < .82:
            return None, best_crop
        _, _, full_frame, photo = max(votes, key=lambda item: item[1])
        return (plate, sum(item[0] for item in votes) / len(votes), full_frame), (full_frame, photo)



def snapshot_path(snapshot: str) -> Path:
    path = DATA_DIR / snapshot
    return path if path.is_file() else ROOT / snapshot


def save_snapshot(camera: CameraConfig, plate: str, frame: np.ndarray) -> str:
    day = datetime.now().strftime("%Y-%m-%d")
    folder = SNAPSHOT_DIR / day
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%H%M%S_%f")
    filename = folder / f"{stamp}_{plate}_{camera.id[:6]}.jpg"
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise OSError("Không mã hóa được ảnh sự kiện")
    encoded.tofile(filename)
    return str(filename.relative_to(DATA_DIR))


class CameraDialog(tk.Toplevel):
    def __init__(self, parent: tk.Misc, camera: CameraConfig | None = None) -> None:
        super().__init__(parent)
        self.title("Camera RTSP")
        self.resizable(False, False)
        self.result: CameraConfig | None = None
        self.name_var = tk.StringVar(value=camera.name if camera else "Camera 1")
        self.url_var = tk.StringVar(value=camera.url if camera else "rtsp://")
        ttk.Label(self, text="Tên camera").grid(row=0, column=0, sticky="w", padx=10, pady=(10, 4))
        ttk.Entry(self, textvariable=self.name_var, width=58).grid(row=1, column=0, padx=10)
        ttk.Label(self, text="RTSP URL").grid(row=2, column=0, sticky="w", padx=10, pady=(10, 4))
        ttk.Entry(self, textvariable=self.url_var, width=58).grid(row=3, column=0, padx=10)
        buttons = ttk.Frame(self); buttons.grid(row=4, column=0, pady=12)
        ttk.Button(buttons, text="Lưu", command=lambda: self._save(camera)).pack(side="left", padx=4)
        ttk.Button(buttons, text="Hủy", command=self.destroy).pack(side="left", padx=4)
        self.transient(parent); self.grab_set(); self.wait_visibility(); self.focus_force()

    def _save(self, old: CameraConfig | None) -> None:
        name, url = self.name_var.get().strip(), self.url_var.get().strip()
        if not name or not (url.startswith("rtsp://") or Path(url).exists()):
            messagebox.showerror("Không hợp lệ", "Nhập tên và URL bắt đầu bằng rtsp:// (hoặc đường dẫn video).", parent=self)
            return
        self.result = CameraConfig(old.id if old else uuid.uuid4().hex, name, url, True,
                                   old.analysis_url if old else "", old.boundary if old else None,
                                   old.capture_zone if old and old.url == url else None)
        self.destroy()


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("RTSP Plate Checker")
        self.geometry("1280x800")
        self.minsize(1000, 650)
        self.events: queue.Queue = queue.Queue()
        self.store = Store()
        self.cameras = {c.id: c for c in load_cameras()}
        self.workers: dict[str, CameraWorker] = {}
        self.analyzer: Analyzer | None = None
        self.preview_photo = None
        self._build_ui()
        self._refresh_camera_list()
        self._load_history()
        self.after(100, self._poll_events)
        self.after(80, self._refresh_preview)
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=8); top.pack(fill="x")
        ttk.Label(top, text="RTSP PLATE CHECKER", font=("Segoe UI", 17, "bold")).pack(side="left")
        self.system_status = ttk.Label(top, text="Sẵn sàng"); self.system_status.pack(side="right")
        body = ttk.Panedwindow(self, orient="horizontal"); body.pack(fill="both", expand=True, padx=8)
        left = ttk.Frame(body, width=260); center = ttk.Frame(body); right = ttk.Frame(body, width=410)
        body.add(left, weight=0); body.add(center, weight=3); body.add(right, weight=2)

        ttk.Label(left, text="CAMERA", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(4, 6))
        self.camera_list = tk.Listbox(left, width=32, height=18, exportselection=False)
        self.camera_list.pack(fill="both", expand=True); self.camera_list.bind("<<ListboxSelect>>", lambda e: None)
        cam_buttons = ttk.Frame(left); cam_buttons.pack(fill="x", pady=6)
        for text, cmd in (("Thêm", self._add_camera), ("Sửa", self._edit_camera), ("Xóa", self._delete_camera)):
            ttk.Button(cam_buttons, text=text, command=cmd).pack(side="left", padx=2)
        ttk.Button(left, text="▶ Bắt đầu tất cả", command=self._start_all).pack(fill="x", pady=2)
        ttk.Button(left, text="■ Dừng tất cả", command=self._stop_all).pack(fill="x", pady=2)

        self.preview = ttk.Label(center, text="Chọn camera và bấm Bắt đầu", anchor="center")
        self.preview.pack(fill="both", expand=True, padx=8, pady=4)
        self.log_box = tk.Text(center, height=8, state="disabled", font=("Consolas", 9))
        self.log_box.pack(fill="x", padx=8, pady=(0, 4))

        history_header = ttk.Frame(right); history_header.pack(fill="x", pady=(4, 6))
        ttk.Label(history_header, text="LỊCH SỬ BIỂN SỐ", font=("Segoe UI", 11, "bold")).pack(side="left")
        ttk.Button(history_header, text="Xuất CSV", command=self._export).pack(side="right")
        self.history = ttk.Treeview(right, columns=("time", "camera", "plate", "conf"), show="headings", height=25)
        for col, title, width in (("time", "Thời gian", 135), ("camera", "Camera", 95), ("plate", "Biển số", 100), ("conf", "Tin cậy", 60)):
            self.history.heading(col, text=title); self.history.column(col, width=width, anchor="center")
        self.history.pack(fill="both", expand=True)
        self.history.bind("<Double-1>", self._open_snapshot)

    def _selected_id(self) -> str | None:
        selection = self.camera_list.curselection()
        if not selection: return None
        return self.camera_list.get(selection[0]).split(" | ", 1)[0]

    def _refresh_camera_list(self) -> None:
        selected = self._selected_id()
        self.camera_list.delete(0, "end")
        for camera in self.cameras.values():
            status = self.workers.get(camera.id).status if camera.id in self.workers else "Đang dừng"
            self.camera_list.insert("end", f"{camera.id} | {camera.name} [{status}]")
        for i in range(self.camera_list.size()):
            if self.camera_list.get(i).startswith((selected or "") + " | "):
                self.camera_list.selection_set(i); break
        if self.camera_list.size() and not self.camera_list.curselection(): self.camera_list.selection_set(0)

    def _add_camera(self) -> None:
        dialog = CameraDialog(self); self.wait_window(dialog)
        if dialog.result: self.cameras[dialog.result.id] = dialog.result; self._save_cameras(); self._refresh_camera_list()

    def _edit_camera(self) -> None:
        cid = self._selected_id()
        if not cid: return
        dialog = CameraDialog(self, self.cameras[cid]); self.wait_window(dialog)
        if dialog.result: self.cameras[cid] = dialog.result; self._save_cameras(); self._refresh_camera_list()

    def _delete_camera(self) -> None:
        cid = self._selected_id()
        if not cid or not messagebox.askyesno("Xóa camera", "Xóa camera này khỏi danh sách?"): return
        if cid in self.workers: self.workers[cid].stop(); self.workers.pop(cid, None)
        self.cameras.pop(cid); self._save_cameras(); self._refresh_camera_list()

    def _start_all(self) -> None:
        if not self.cameras: messagebox.showinfo("Chưa có camera", "Hãy thêm ít nhất một RTSP URL."); return
        for cid, camera in self.cameras.items():
            worker = self.workers.get(cid) or CameraWorker(camera, self.events)
            self.workers[cid] = worker; worker.start()
        if not self.analyzer or not self.analyzer.thread or not self.analyzer.thread.is_alive():
            self.analyzer = Analyzer(self.workers, self.cameras, self.store, self.events); self.analyzer.start()
        self._log("Đã bắt đầu các camera.")

    def _stop_all(self) -> None:
        if self.analyzer: self.analyzer.stop(); self.analyzer = None
        for worker in self.workers.values(): worker.stop()
        self._log("Đã yêu cầu dừng tất cả camera.")

    def _poll_events(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "log": self._log(event[1])
                elif event[0] == "system_status": self.system_status.config(text=event[1]); self._log(event[1])
                elif event[0] == "camera_status": self._refresh_camera_list()
                elif event[0] == "detection": self._insert_history(event[1], top=True)
                elif event[0] == "track_detection" and event[2] is not None:
                    self._insert_history(event[2], top=True, object_type=event[1][3])
        except queue.Empty: pass
        self.after(100, self._poll_events)

    def _refresh_preview(self) -> None:
        cid = self._selected_id()
        worker = self.workers.get(cid) if cid else None
        frame, _ = worker.get_frame(True) if worker else (None, 0)
        if frame is not None:
            h, w = frame.shape[:2]
            max_w, max_h = max(320, self.preview.winfo_width() - 8), max(240, self.preview.winfo_height() - 8)
            scale = min(max_w / w, max_h / h, 1.0)
            if scale != 1: frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.preview_photo = ImageTk.PhotoImage(image); self.preview.config(image=self.preview_photo, text="")
        self.after(80, self._refresh_preview)

    def _load_history(self) -> None:
        for row in reversed(self.store.recent()): self._insert_history(row, top=True)

    def _insert_history(self, row: tuple, top: bool, object_type: str | None = None) -> None:
        rid, timestamp, camera, plate, confidence, snapshot = row
        self.history.insert("", 0 if top else "end", iid=str(rid), values=(timestamp.replace("T", " "), camera, display_plate(plate, object_type), f"{confidence:.0%}"), tags=(snapshot,))

    def _open_snapshot(self, _event=None) -> None:
        selected = self.history.selection()
        if not selected: return
        tags = self.history.item(selected[0], "tags")
        if tags:
            path = snapshot_path(tags[0])
            if path.exists(): os.startfile(path)

    def _export(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path: self.store.export_csv(path); self._log(f"Đã xuất {path}")

    def _save_cameras(self) -> None: CONFIG_FILE.write_text(json.dumps([asdict(c) for c in self.cameras.values()], ensure_ascii=False, indent=2), encoding="utf-8")
    def _log(self, text: str) -> None:
        self.log_box.config(state="normal"); self.log_box.insert("end", f"{datetime.now():%H:%M:%S} | {text}\n"); self.log_box.see("end"); self.log_box.config(state="disabled")
    def _close(self) -> None: self._stop_all(); self.after(300, self.destroy)


def load_cameras() -> list[CameraConfig]:
    try: return [CameraConfig(**item) for item in json.loads(CONFIG_FILE.read_text(encoding="utf-8"))]
    except Exception: return []


if __name__ == "__main__":
    App().mainloop()
