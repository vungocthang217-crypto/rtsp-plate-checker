from __future__ import annotations

import subprocess
import threading
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import re

from app import CameraConfig, ROOT


def _ffmpeg_bin(name: str) -> Path | None:
    candidates = [
        ROOT.parent / "rtsp-youtube-bridge" / "tools" / "ffmpeg" / "bin" / f"{name}.exe",
        ROOT.parent / "rtsp-youtube-bridge" / "tools" / "ffmpeg-btbn" /
        "ffmpeg-n9.0-latest-win64-gpl-9.0" / "bin" / f"{name}.exe",
    ]
    bundled = next((path for path in candidates if path.is_file()), None)
    installed = shutil.which(name) if bundled is None else None
    return bundled or (Path(installed) if installed else None)


def build_playback_urls(camera: CameraConfig, event_time: str, end_time: str | None = None,
                        before_seconds: int = 3, after_seconds: int = 5) -> tuple[list[str], int]:
    """Build Hikvision-compatible RTSP playback URLs without storing video locally."""
    source = urlsplit(camera.url)
    match = re.search(r"/Streaming/Channels/(\d+)\d{2}(?:/|$)", source.path, re.IGNORECASE)
    channel = int(match.group(1)) if match else 1
    track = channel * 100 + 1

    local_event = datetime.fromisoformat(event_time)
    local_zone = datetime.now().astimezone().tzinfo
    if local_event.tzinfo is None:
        local_event = local_event.replace(tzinfo=local_zone)
    finish_event = datetime.fromisoformat(end_time) if end_time else local_event
    if finish_event.tzinfo is None:
        finish_event = finish_event.replace(tzinfo=local_zone)
    start_local = local_event - timedelta(seconds=before_seconds)
    end_local = finish_event + timedelta(seconds=after_seconds)
    start_local = start_local.replace(microsecond=0)
    if end_local.microsecond:
        end_local = end_local.replace(microsecond=0) + timedelta(seconds=1)
    end_local = max(end_local, start_local + timedelta(seconds=1))
    start_utc = start_local.astimezone(timezone.utc)
    end_utc = end_local.astimezone(timezone.utc)

    def stamp(value: datetime) -> str:
        return value.strftime("%Y%m%dT%H%M%SZ")

    base = urlunsplit((source.scheme, source.netloc, "", "", ""))
    # This Hikvision firmware interprets the timestamp as camera-local time even
    # though its RTSP syntax includes a trailing Z. Try local first; UTC remains
    # as a fallback for other firmware versions.
    time_pairs = [(stamp(start_local), stamp(end_local)), (stamp(start_utc), stamp(end_utc))]
    urls: list[str] = []
    for start, end in time_pairs:
        urls.extend([
            f"{base}/Streaming/tracks/{track}/?starttime={start}&endtime={end}",
            f"{base}/Streaming/tracks/{track}?starttime={start}&endtime={end}",
        ])
    return urls, int((end_local - start_local).total_seconds())


def launch_playback(camera: CameraConfig, event_time: str, end_time: str | None, status_callback,
                    before_seconds: int = 10, after_seconds: int = 10) -> None:
    """Probe supported playback URL in a worker, then open a temporary ffplay window."""
    def worker() -> None:
        ffprobe = _ffmpeg_bin("ffprobe")
        ffplay = _ffmpeg_bin("ffplay")
        if not ffprobe or not ffplay:
            status_callback(False, "Không tìm thấy bộ phát video ffplay.")
            return
        urls, duration = build_playback_urls(camera, event_time, end_time, before_seconds, after_seconds)
        working_url = None
        for url in urls:
            try:
                result = subprocess.run(
                    [str(ffprobe), "-v", "error", "-rtsp_transport", "tcp",
                     "-select_streams", "v:0", "-show_entries", "stream=codec_name",
                     "-of", "default=nw=1:nk=1", url],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=12,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if result.returncode == 0 and result.stdout.strip():
                    working_url = url
                    break
            except (subprocess.TimeoutExpired, OSError):
                continue
        if not working_url:
            status_callback(False, "Camera/đầu ghi không có bản ghi tại thời điểm này hoặc chưa bật lưu thẻ nhớ.")
            return
        try:
            subprocess.Popen(
                [str(ffplay), "-loglevel", "warning", "-rtsp_transport", "tcp",
                 "-window_title", f"Xem lại {event_time.replace('T', ' ')} - Ngọc Thắng_0333018264",
                 "-autoexit", "-t", str(duration), "-x", "1280", "-y", "720", working_url],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            status_callback(True, "Đang mở video trực tiếp từ camera (không lưu trên máy).")
        except OSError as exc:
            status_callback(False, f"Không mở được trình phát: {exc}")

    threading.Thread(target=worker, daemon=True, name="rtsp-playback-launcher").start()
