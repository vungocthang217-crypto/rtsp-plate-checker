from __future__ import annotations

import json
import calendar
import os
import queue
import shutil
import sqlite3
import subprocess
import uuid
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from appearance import FIELDS as APPEARANCE_FIELDS
from app import (ROOT, CONFIG_FILE, DATA_DIR, DATA_SETTINGS_FILE, DB_FILE, SNAPSHOT_DIR,
                 CameraConfig, CameraWorker, Analyzer, Store, load_cameras, snapshot_path)
from playback import launch_playback
from telegram_notify import (TelegramNotifier, load_telegram_settings, make_access_verifier,
                             save_telegram_settings as write_telegram_settings)

UI_SETTINGS_FILE = ROOT / "ui-settings.json"
TELEGRAM_SETTINGS_FILE = ROOT / "telegram-settings.json"
DEFAULT_APP_NAME = "NGỌC THẮNG_0333018264"


def load_app_name():
    try:
        value = json.loads(UI_SETTINGS_FILE.read_text(encoding="utf-8")).get("app_name", "").strip()
        return value or DEFAULT_APP_NAME
    except (OSError, ValueError, TypeError):
        return DEFAULT_APP_NAME

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG = "#111a33"
PANEL = "#1b263f"
PANEL_2 = "#151f38"
CARD = "#202b45"
CYAN = "#26d7df"
BLUE = "#2875d8"
PURPLE = "#8e62e8"
GREEN = "#26e07f"
RED = "#ff626d"
AMBER = "#ffb52e"
TEXT = "#f5f7ff"
MUTED = "#99a6c1"
BORDER = "#3a4661"


def clear_ctk_label_image(label, **kwargs):
    """Detach the underlying Tk image before releasing its CTkImage."""
    native_label = getattr(label, "_label", None)
    if native_label is not None:
        native_label.configure(image="")
    label.configure(image=None, **kwargs)


def camera_status_color(status: str) -> str:
    if status == "Trực tuyến": return GREEN
    if "kết nối" in status.lower(): return AMBER
    return MUTED


class CameraEditor(ctk.CTkToplevel):
    def __init__(self, parent, camera: CameraConfig | None = None):
        super().__init__(parent)
        self.title("Camera RTSP")
        self.geometry("620x400")
        self.configure(fg_color=BG)
        self.resizable(False, False)
        self.result = None
        self.name_var = tk.StringVar(value=camera.name if camera else "Camera 1")
        self.url_var = tk.StringVar(value=camera.url if camera else "rtsp://")
        self.analysis_var = tk.StringVar(value=camera.analysis_url if camera else "")
        ctk.CTkLabel(self, text="THÊM CAMERA RTSP", font=("Segoe UI", 22, "bold")).pack(anchor="w", padx=24, pady=(24, 14))
        ctk.CTkEntry(self, textvariable=self.name_var, height=44, placeholder_text="Tên camera").pack(fill="x", padx=24, pady=6)
        ctk.CTkEntry(self, textvariable=self.url_var, height=44, placeholder_text="rtsp://user:password@host:554/...").pack(fill="x", padx=24, pady=6)
        ctk.CTkLabel(self, text="Luồng quét nền tiết kiệm (không bắt buộc)", text_color=MUTED).pack(anchor="w", padx=24, pady=(10, 0))
        ctk.CTkEntry(self, textvariable=self.analysis_var, height=44, placeholder_text="Ví dụ: .../Streaming/Channels/0102").pack(fill="x", padx=24, pady=6)
        row = ctk.CTkFrame(self, fg_color="transparent"); row.pack(fill="x", padx=24, pady=18)
        ctk.CTkButton(row, text="Hủy", fg_color=PANEL, hover_color=CARD, command=self.destroy).pack(side="right", padx=5)
        ctk.CTkButton(row, text="Lưu camera", fg_color=BLUE, hover_color="#3487ed", command=lambda: self._save(camera)).pack(side="right", padx=5)
        self.transient(parent); self.grab_set(); self.after(100, self.focus_force)

    def _save(self, old):
        name, url = self.name_var.get().strip(), self.url_var.get().strip()
        if not name or not (url.startswith("rtsp://") or Path(url).exists()):
            messagebox.showerror("Không hợp lệ", "Nhập tên và RTSP URL hợp lệ.", parent=self); return
        analysis_url = self.analysis_var.get().strip()
        if analysis_url and not analysis_url.startswith("rtsp://"):
            messagebox.showerror("Không hợp lệ", "Luồng quét nền phải bắt đầu bằng rtsp://", parent=self); return
        self.result = CameraConfig(old.id if old else uuid.uuid4().hex, name, url, True, analysis_url,
                                   old.boundary if old else None,
                                   old.capture_zone if old and old.url == url else None)
        self.destroy()


class BoundaryEditor(ctk.CTkToplevel):
    def __init__(self, parent, camera: CameraConfig, frame):
        super().__init__(parent)
        self.title(f"Đặt ranh giới — {camera.name}")
        self.configure(fg_color=BG);self.resizable(False,False);self.result=None;self.photo=None
        self.source=frame.copy();height,width=frame.shape[:2]
        scale=min(1000/width,580/height);self.view_w=int(width*scale);self.view_h=int(height*scale)
        self.points=[]
        if camera.boundary and len(camera.boundary)==4:
            self.points=[(camera.boundary[0],camera.boundary[1]),(camera.boundary[2],camera.boundary[3])]
        ctk.CTkLabel(self,text="VẼ RANH GIỚI ĐẾM",font=("Segoe UI",22,"bold"),text_color=TEXT).pack(anchor="w",padx=20,pady=(18,2))
        ctk.CTkLabel(self,text="Bấm 2 điểm trên mặt đường. Chỉ khi tâm người/xe cắt qua đường này app mới chụp ảnh.",
                     text_color=MUTED,font=("Segoe UI",14)).pack(anchor="w",padx=20,pady=(0,10))
        self.image=ctk.CTkLabel(self,text="",width=self.view_w,height=self.view_h,fg_color="#080e1d")
        self.image.pack(padx=20);self.image.bind("<Button-1>",self._click)
        buttons=ctk.CTkFrame(self,fg_color="transparent");buttons.pack(fill="x",padx=20,pady=14)
        ctk.CTkButton(buttons,text="Hủy",fg_color=PANEL,command=self.destroy).pack(side="right",padx=4)
        ctk.CTkButton(buttons,text="Lưu ranh giới",fg_color=BLUE,command=self._save).pack(side="right",padx=4)
        ctk.CTkButton(buttons,text="Xóa ranh giới",fg_color="#7b2632",command=self._clear).pack(side="left",padx=4)
        self._render();self.transient(parent);self.grab_set();self.after(100,self.focus_force)

    def _click(self,event):
        point=(max(0,min(1,event.x/self.view_w)),max(0,min(1,event.y/self.view_h)))
        if len(self.points)>=2:self.points=[]
        self.points.append(point);self._render()

    def _render(self):
        frame=cv2.resize(self.source,(self.view_w,self.view_h),interpolation=cv2.INTER_AREA)
        pixels=[(int(x*self.view_w),int(y*self.view_h)) for x,y in self.points]
        for point in pixels:cv2.circle(frame,point,8,(0,80,255),-1)
        if len(pixels)==2:
            cv2.line(frame,pixels[0],pixels[1],(0,80,255),4)
            cv2.putText(frame,"RANH GIOI DEM",(pixels[0][0],max(28,pixels[0][1]-10)),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,80,255),2)
        img=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        new_photo=ctk.CTkImage(light_image=img,dark_image=img,size=(self.view_w,self.view_h))
        old_photo=self.photo
        self.image.configure(image=new_photo)
        self.photo=new_photo

    def _save(self):
        if len(self.points)!=2:
            messagebox.showwarning("Chưa đủ điểm","Hãy bấm 2 điểm để tạo ranh giới.",parent=self);return
        self.result=[self.points[0][0],self.points[0][1],self.points[1][0],self.points[1][1]];self.destroy()

    def _clear(self):
        self.result=[];self.destroy()


class CaptureZoneEditor(ctk.CTkToplevel):
    def __init__(self, parent, camera: CameraConfig, frame):
        super().__init__(parent)
        self.title(f"Vùng chụp ảnh — {camera.name}")
        self.configure(fg_color=BG)
        self.resizable(False, False)
        self.transient(parent)
        self.result = None
        self.points = [tuple(point) for point in (camera.capture_zone or [])]
        height, width = frame.shape[:2]
        scale = min(1, 1000 / width, 550 / height,
                    (self.winfo_screenwidth() - 100) / width, (self.winfo_screenheight() - 250) / height)
        self.view_w, self.view_h = max(1, int(width * scale)), max(1, int(height * scale))
        ctk.CTkLabel(self, text="Bấm 4 góc quanh đoạn đường giữa hai vạch, theo thứ tự quanh mép vùng.",
                     wraplength=self.view_w).pack(padx=16, pady=(14, 8))
        self.canvas = tk.Canvas(self, width=self.view_w, height=self.view_h, highlightthickness=0)
        self.canvas.pack(padx=16)
        self.canvas.bind("<Button-1>", self.add_point)
        thumbnail = cv2.resize(frame, (self.view_w, self.view_h), interpolation=cv2.INTER_AREA)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB)), master=self.canvas)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        controls = ctk.CTkFrame(self, fg_color="transparent")
        controls.pack(fill="x", padx=16, pady=12)
        ctk.CTkButton(controls, text="Xóa vùng", width=100, command=self.clear_zone).pack(side="left", padx=3)
        ctk.CTkButton(controls, text="Vẽ lại", width=90, command=self.redraw_zone).pack(side="left", padx=3)
        ctk.CTkButton(controls, text="Lưu vùng", width=100, command=self.save_zone).pack(side="right", padx=3)
        ctk.CTkButton(controls, text="Hủy", width=75, command=self.destroy).pack(side="right", padx=3)
        self.render()
        self.lift()
        self.grab_set()

    def add_point(self, event):
        if len(self.points) == 4:
            self.points.clear()
        self.points.append((min(1., max(0., event.x / self.view_w)),
                            min(1., max(0., event.y / self.view_h))))
        self.render()

    def redraw_zone(self):
        self.points.clear()
        self.render()

    def render(self):
        self.canvas.delete("zone")
        points = [(x * self.view_w, y * self.view_h) for x, y in self.points]
        if len(points) == 4:
            self.canvas.create_polygon(*points, outline=CYAN, fill="", width=3, tags="zone")
        elif len(points) > 1:
            self.canvas.create_line(*points, fill=CYAN, width=3, tags="zone")
        for index, (x, y) in enumerate(points, 1):
            self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill=CYAN, outline="", tags="zone")
            self.canvas.create_text(x + 10, y - 10, text=str(index), fill=TEXT,
                                    font=("Segoe UI", 12, "bold"), tags="zone")

    def save_zone(self):
        contour = np.asarray(self.points, dtype=np.float32)
        if len(self.points) != 4 or not cv2.isContourConvex(contour) or cv2.contourArea(contour) < .0005:
            messagebox.showwarning("Vùng chưa hợp lệ", "Chọn đủ 4 góc theo thứ tự quanh đoạn đường.", parent=self)
            return
        self.result = [list(point) for point in self.points]
        self.destroy()

    def clear_zone(self):
        self.result = []
        self.destroy()


class CameraTile(ctk.CTkFrame):
    def __init__(self, parent, camera: CameraConfig, command=None, compact=False):
        super().__init__(parent, fg_color="#090f20", corner_radius=18, border_width=1, border_color=BORDER)
        self.camera = camera
        self.command = command
        self.compact = compact
        self.photo = None
        self.image_label = ctk.CTkLabel(self, text="Đang chờ hình…", text_color=MUTED, fg_color="#090f20")
        self.image_label.pack(fill="both", expand=True, padx=2, pady=2)
        footer = ctk.CTkFrame(self, fg_color="#10182c", corner_radius=12, height=36)
        footer.place(relx=0.04, rely=0.82, relwidth=0.72 if not compact else 0.9)
        self.dot = ctk.CTkLabel(footer, text="●", text_color=MUTED, width=18, font=("Segoe UI", 14))
        self.dot.pack(side="left", padx=(8, 2))
        self.name = ctk.CTkLabel(footer, text=camera.name, text_color=TEXT, font=("Segoe UI", 14, "bold"))
        self.name.pack(side="left", padx=2, pady=5)
        if command:
            for widget in (self, self.image_label, footer, self.name, self.dot):
                widget.bind("<Button-1>", lambda _e: command(camera.id))

    def update_status(self, status: str):
        self.dot.configure(text_color=camera_status_color(status))

    def update_frame(self, frame):
        if frame is None: return
        w = max(260, self.winfo_width() - 4); h = max(150, self.winfo_height() - 4)
        fh, fw = frame.shape[:2]
        scale = max(w / fw, h / fh)
        resized = cv2.resize(frame, (int(fw * scale), int(fh * scale)), interpolation=cv2.INTER_AREA)
        y = max(0, (resized.shape[0] - h) // 2); x = max(0, (resized.shape[1] - w) // 2)
        cropped = resized[y:y+h, x:x+w]
        image = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
        new_photo = ctk.CTkImage(light_image=image, dark_image=image, size=(w, h))
        old_photo = self.photo
        self.image_label.configure(image=new_photo, text="")
        self.photo = new_photo

    def set_background_mode(self):
        clear_ctk_label_image(self.image_label,text="AI ĐANG QUÉT NỀN\nKhông hiển thị live để giảm tải",text_color=MUTED)
        self.photo = None


class StatCard(ctk.CTkFrame):
    def __init__(self, parent, icon, title, color):
        super().__init__(parent, fg_color=CARD, corner_radius=18, border_width=1, border_color=color)
        ctk.CTkLabel(self, text=icon, text_color=color, font=("Segoe UI Symbol", 26)).pack(anchor="w", padx=18, pady=(14, 0))
        ctk.CTkLabel(self, text=title, text_color=MUTED, font=("Segoe UI", 14)).pack(anchor="w", padx=18, pady=(2, 0))
        self.value = ctk.CTkLabel(self, text="0", text_color=TEXT, font=("Segoe UI", 30, "bold"))
        self.value.pack(anchor="w", padx=18, pady=(0, 12))


VEHICLE_FILTERS = {"motorcycle": "Xe máy", "car": "Ô tô", "bicycle": "Xe đạp",
                   "bus": "Xe buýt", "truck": "Xe tải"}
PERIOD_MODES = ("Hôm nay", "Chọn ngày", "Khoảng ngày", "Trong tháng")


def period_bounds(mode, first, last):
    today = date.today()
    if mode == "Hôm nay":
        return today, today
    if mode == "Trong tháng":
        return first.replace(day=1), first.replace(day=calendar.monthrange(first.year, first.month)[1])
    return first, last if mode == "Khoảng ngày" else first


class CalendarPicker(ctk.CTkToplevel):
    def __init__(self, parent, selected, on_select):
        super().__init__(parent)
        self.title("Chọn ngày")
        self.configure(fg_color=BG)
        self.transient(parent)
        self.resizable(False, False)
        self.month = selected.replace(day=1)
        self.selected = selected
        self.on_select = on_select
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=14, pady=12)
        ctk.CTkButton(header, text="‹", width=32, command=lambda: self.shift(-1)).pack(side="left")
        ctk.CTkButton(header, text="›", width=32, command=lambda: self.shift(1)).pack(side="right")
        self.title_label = ctk.CTkLabel(header, text="")
        self.title_label.pack(expand=True, padx=8)
        self.days = ctk.CTkFrame(self, fg_color="transparent")
        self.days.pack(padx=14, pady=(0, 14))
        self.render()
        self.lift()
        self.grab_set()

    def shift(self, delta):
        index = self.month.year * 12 + self.month.month - 1 + delta
        year, month = divmod(index, 12)
        if 1 <= year <= 9999:
            self.month = date(year, month + 1, 1)
            self.render()

    def render(self):
        for child in self.days.winfo_children():
            child.destroy()
        self.title_label.configure(text=f"Tháng {self.month:%m/%Y}")
        for col, name in enumerate(("T2", "T3", "T4", "T5", "T6", "T7", "CN")):
            ctk.CTkLabel(self.days, text=name, width=40).grid(row=0, column=col)
        for row, week in enumerate(calendar.monthcalendar(self.month.year, self.month.month), 1):
            for col, day in enumerate(week):
                if day:
                    value = self.month.replace(day=day)
                    ctk.CTkButton(self.days, text=str(day), width=40, height=34,
                                  fg_color=BLUE if value == self.selected else CARD,
                                  command=lambda d=value: self.choose(d)).grid(row=row, column=col, padx=2, pady=2)

    def choose(self, day):
        self.grab_release()
        self.destroy()
        self.on_select(day)


class StatFilterDialog(ctk.CTkToplevel):
    def __init__(self, parent, title, period, vehicle_types, on_apply):
        super().__init__(parent)
        self.title(f"Lọc {title.lower()}")
        self.configure(fg_color=BG)
        self.transient(parent)
        self.resizable(False, False)
        self.on_apply = on_apply
        self.mode, self.first, self.last = period
        mode_picker = ctk.CTkOptionMenu(self, values=list(PERIOD_MODES), command=self.set_mode, width=270)
        mode_picker.set(self.mode)
        mode_picker.pack(padx=20, pady=(18, 8))
        self.date_controls = ctk.CTkFrame(self, fg_color="transparent")
        self.date_controls.pack(fill="x", padx=20)
        self.vehicle_vars = {}
        if vehicle_types is not None:
            choices = ctk.CTkFrame(self, fg_color=PANEL)
            choices.pack(fill="x", padx=20, pady=8)
            for index, (key, label) in enumerate(VEHICLE_FILTERS.items()):
                var = tk.BooleanVar(value=key in vehicle_types)
                self.vehicle_vars[key] = var
                ctk.CTkCheckBox(choices, text=label, variable=var).grid(
                    row=index // 2, column=index % 2, sticky="w", padx=12, pady=6)
        self.error = ctk.CTkLabel(self, text="", text_color=RED)
        self.error.pack(padx=20)
        ctk.CTkButton(self, text="Áp dụng", command=self.apply).pack(padx=20, pady=(0, 16))
        self.set_mode(self.mode)
        self.lift()

    def set_mode(self, mode):
        self.mode = mode
        self.error.configure(text="")
        for child in self.date_controls.winfo_children():
            child.destroy()
        if mode == "Hôm nay":
            return
        label = {"Chọn ngày": "Ngày", "Trong tháng": "Tháng", "Khoảng ngày": "Từ ngày"}[mode]
        self.date_button("first", label)
        if mode == "Khoảng ngày":
            self.date_button("last", "Đến ngày")

    def date_button(self, field, label):
        selected = getattr(self, field)
        value = selected.strftime("%m/%Y" if self.mode == "Trong tháng" else "%d/%m/%Y")
        ctk.CTkButton(self.date_controls, text=f"{label}  ·  {value}", fg_color=CARD,
                      command=lambda: CalendarPicker(self, selected, lambda day: self.select(field, day))
                      ).pack(fill="x", pady=4)

    def select(self, field, day):
        setattr(self, field, day)
        self.set_mode(self.mode)

    def apply(self):
        if self.mode == "Khoảng ngày" and self.first > self.last:
            self.error.configure(text="Ngày kết thúc phải từ ngày bắt đầu trở đi.")
            return
        selected = tuple(key for key, var in self.vehicle_vars.items() if var.get())
        self.on_apply((self.mode, self.first, self.last), selected)
        self.destroy()


class FlowChart(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, bg=PANEL, highlightthickness=0, height=210, cursor="hand2")
        self.data = [0] * 24
        self.selected_hour = None
        self.bind("<Configure>", lambda _e: self.draw())
        self.bind("<Button-1>", self.select_hour)

    def set_data(self, values):
        if self.data != values:
            self.data = values
            self.draw()

    def select_hour(self, event):
        left, right = 54, self.winfo_width() - 20
        if right <= left or not left - 8 <= event.x <= right + 8:
            return
        self.selected_hour = max(0, min(23, round((event.x - left) * 23 / (right - left))))
        self.draw()

    def draw(self):
        self.delete("all"); w, h = self.winfo_width(), self.winfo_height()
        if w < 100: return
        left, right, top, bottom = 54, w - 20, 22, h - 34
        max_v = max(max(self.data), 4)
        for i in range(5):
            y = top + (bottom-top) * i / 4
            self.create_line(left, y, right, y, fill="#33405b")
            self.create_text(left-10, y, text=str(round(max_v*(4-i)/4)), fill=MUTED, anchor="e", font=("Segoe UI", 9))
        points = []
        for hour, value in enumerate(self.data):
            x = left + (right-left) * hour / 23
            y = bottom - (bottom-top) * value / max_v
            points.extend((x, y))
        if len(points) >= 4:
            self.create_line(*points, fill=CYAN, width=3, smooth=True)
        for hour in (0, 4, 8, 12, 16, 20, 23):
            x = left + (right-left) * hour / 23
            self.create_text(x, bottom+18, text=f"{hour:02}:00", fill=MUTED, font=("Segoe UI", 9))
        if self.selected_hour is not None:
            hour = self.selected_hour
            x, y = points[hour * 2:hour * 2 + 2]
            self.create_line(x, top, x, bottom, fill=MUTED, dash=(3, 4))
            self.create_oval(x-5, y-5, x+5, y+5, fill=CYAN, outline=TEXT)
            end = f"{hour+1:02}:00"
            info = f"{hour:02}:00–{end}  ·  {self.data[hour]} xe"
            center = min(max(x, left + 90), right - 90) if right - left >= 180 else (left + right) / 2
            bubble_y = y - 26 if y >= top + 26 else y + 26
            label = self.create_text(center, bubble_y, text=info, fill=TEXT, font=("Segoe UI", 11, "bold"))
            x1, y1, x2, y2 = self.bbox(label)
            box = self.create_rectangle(x1-10, y1-5, x2+10, y2+5, fill=PANEL_2, outline=CYAN)
            self.tag_raise(label, box)


class OverviewPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=BG); self.app = app; self.tiles = {}
        today = date.today()
        self.periods = [("Hôm nay", today, today)] * 3
        self.vehicle_types = tuple(VEHICLE_FILTERS)
        self.stat_filters = []
        header = ctk.CTkFrame(self, fg_color="transparent"); header.pack(fill="x", padx=22, pady=(18, 10))
        title = ctk.CTkFrame(header, fg_color="transparent"); title.pack(side="left")
        ctk.CTkLabel(title, text="Tổng quan", text_color=TEXT, font=("Segoe UI", 30, "bold")).pack(anchor="w")
        self.online = ctk.CTkLabel(title, text="● 0 camera trực tuyến", text_color=GREEN, font=("Segoe UI", 15))
        self.online.pack(anchor="w")
        ctk.CTkButton(header, text="＋ Thêm camera", width=145, height=40, fg_color=BLUE, command=app.add_camera).pack(side="right", padx=(8, 0))
        ctk.CTkButton(header, text="▶ Bắt đầu tất cả", width=155, height=40, fg_color=PANEL, hover_color=CARD, command=app.start_all).pack(side="right")
        ctk.CTkButton(header, text="Xem lại sự kiện", width=145, height=40, fg_color=PANEL, hover_color=CARD,
                      command=lambda: app.open_lookup("all")).pack(side="right", padx=(0, 8))

        self.camera_grid = ctk.CTkFrame(self, fg_color="transparent"); self.camera_grid.pack(fill="x", padx=22)
        self.camera_grid.grid_columnconfigure((0, 1), weight=1); self.camera_grid.grid_rowconfigure((0, 1), weight=1)
        self.camera_grid.configure(height=365); self.camera_grid.pack_propagate(False)

        stats = ctk.CTkFrame(self, fg_color="transparent"); stats.pack(fill="x", padx=22, pady=14)
        stats.grid_columnconfigure((0,1,2,3), weight=1)
        specs = [("♙","Người",CYAN),("▣","Phương tiện",PURPLE),("⌕","Biển số đọc được",GREEN),("⚠","Cần kiểm tra hôm nay",RED)]
        self.stats=[]
        for i, spec in enumerate(specs):
            card=StatCard(stats,*spec); card.grid(row=0,column=i,sticky="nsew",padx=(0 if i==0 else 6,0)); self.stats.append(card)
            if i < 3:
                button = ctk.CTkButton(card, text="Hôm nay ▾", fg_color=PANEL, height=30,
                                       command=lambda index=i, title=spec[1]: self.open_stat_filter(index, title))
                button.pack(anchor="w", padx=18, pady=(0, 12))
                self.stat_filters.append(button)

        chart_panel = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=18, border_width=1, border_color=BORDER)
        chart_panel.pack(fill="both", expand=True, padx=22, pady=(0,18))
        self.chart_title=ctk.CTkLabel(chart_panel,text="Lưu lượng xe theo giờ · Hôm nay",text_color=TEXT,font=("Segoe UI",17,"bold"))
        self.chart_title.pack(anchor="w",padx=18,pady=(14,0))
        ctk.CTkLabel(chart_panel,text="Bấm vào biểu đồ để xem số xe trong từng giờ",text_color=MUTED).pack(anchor="w",padx=18)
        self.chart=FlowChart(chart_panel); self.chart.pack(fill="both",expand=True,padx=10,pady=(2,10))

    def rebuild_cameras(self):
        for child in self.camera_grid.winfo_children(): child.destroy()
        self.tiles={}
        cameras=list(self.app.cameras.values())[:4]
        if not cameras:
            ctk.CTkLabel(self.camera_grid,text="Chưa có camera\nBấm “Thêm camera” để bắt đầu",text_color=MUTED,font=("Segoe UI",18)).place(relx=.5,rely=.5,anchor="center"); return
        for i,camera in enumerate(cameras):
            tile=CameraTile(self.camera_grid,camera,lambda cid:self.app.open_camera(cid))
            tile.grid(row=i//2,column=i%2,sticky="nsew",padx=5,pady=5); self.tiles[camera.id]=tile

    def refresh_stats(self):
        data=self.app.store.dashboard_stats(tuple(period_bounds(*period) for period in self.periods), self.vehicle_types)
        online=sum(1 for w in self.app.workers.values() if w.status=="Trực tuyến")
        self.online.configure(text=f"● {online} camera trực tuyến")
        for card,value in zip(self.stats,(data["persons"],data["vehicles"],data["plates"],data["warnings"])): card.value.configure(text=str(value))
        self.chart.set_data(data["hourly"])

    def open_stat_filter(self, index, title):
        kinds = self.vehicle_types if index == 1 else None
        StatFilterDialog(self.app, title, self.periods[index], kinds,
                         lambda period, selected: self.apply_stat_filter(index, period, selected))

    def apply_stat_filter(self, index, period, selected):
        self.periods[index] = period
        mode, first, last = period
        labels = {"Hôm nay": "Hôm nay", "Chọn ngày": first.strftime("%d/%m/%Y"),
                  "Trong tháng": first.strftime("%m/%Y"), "Khoảng ngày": f"{first:%d/%m} – {last:%d/%m}"}
        suffix = ""
        if index == 1:
            self.vehicle_types = selected
            self.chart_title.configure(text=f"Lưu lượng xe theo giờ · {labels[mode]}")
            suffix = f" · {len(selected)} loại"
        self.stat_filters[index].configure(text=f"{labels[mode]}{suffix} ▾")
        self.refresh_stats()


class CamerasPage(ctk.CTkFrame):
    def __init__(self,parent,app):
        super().__init__(parent,fg_color=BG); self.app=app; self.selected=None; self.photo=None
        header=ctk.CTkFrame(self,fg_color="transparent"); header.pack(fill="x",padx=22,pady=18)
        ctk.CTkLabel(header,text="Camera",font=("Segoe UI",30,"bold"),text_color=TEXT).pack(side="left")
        ctk.CTkButton(header,text="＋ Thêm camera",fg_color=BLUE,command=app.add_camera).pack(side="right")
        body=ctk.CTkFrame(self,fg_color="transparent"); body.pack(fill="both",expand=True,padx=22,pady=(0,18))
        self.list=ctk.CTkScrollableFrame(body,width=300,fg_color=PANEL,corner_radius=18); self.list.pack(side="left",fill="y",padx=(0,12))
        viewer=ctk.CTkFrame(body,fg_color=PANEL,corner_radius=18,border_width=1,border_color=BORDER); viewer.pack(side="left",fill="both",expand=True)
        self.title=ctk.CTkLabel(viewer,text="Chọn camera",font=("Segoe UI",20,"bold")); self.title.pack(anchor="w",padx=18,pady=14)
        buttons=ctk.CTkFrame(viewer,fg_color="transparent"); buttons.pack(fill="x",padx=18,pady=(0,16))
        self.preview=ctk.CTkLabel(viewer,text="Chưa có hình",fg_color="#080e1d",corner_radius=14); self.preview.pack(fill="both",expand=True,padx=18,pady=(0,12))
        ctk.CTkButton(buttons,text="▶ Bắt đầu",width=92,fg_color=BLUE,command=self._start).pack(side="left",padx=4)
        ctk.CTkButton(buttons,text="■ Dừng",width=76,fg_color=PANEL_2,command=self._stop).pack(side="left",padx=4)
        ctk.CTkButton(buttons,text="Đặt ranh giới",width=105,fg_color="#a34716",command=self._boundary).pack(side="left",padx=4)
        ctk.CTkButton(buttons,text="Vùng chụp ảnh",width=110,fg_color=BLUE,command=self._capture_zone).pack(side="left",padx=4)
        ctk.CTkButton(buttons,text="Sửa",width=60,fg_color=PANEL_2,command=self._edit).pack(side="right",padx=4)
        ctk.CTkButton(buttons,text="Xóa",width=60,fg_color="#7b2632",command=self._delete).pack(side="right",padx=4)

    def rebuild(self):
        for child in self.list.winfo_children(): child.destroy()
        for camera in self.app.cameras.values():
            worker=self.app.workers.get(camera.id); status=worker.status if worker else "Đang dừng"
            btn=ctk.CTkButton(self.list,text=f"●  {camera.name}\n{status}",anchor="w",height=64,fg_color=CARD if camera.id==self.selected else PANEL_2,
                              text_color=TEXT,hover_color=CARD,command=lambda cid=camera.id:self.select(cid))
            btn.pack(fill="x",pady=4)
        if not self.selected and self.app.cameras: self.select(next(iter(self.app.cameras)))

    def select(self,cid):
        self.selected=cid; camera=self.app.cameras.get(cid)
        if camera:self.title.configure(text=camera.name)
        self.rebuild()
    def _start(self):
        if self.selected:self.app.start_camera(self.selected)
    def _stop(self):
        if self.selected:self.app.stop_camera(self.selected)
    def _edit(self):
        if self.selected:self.app.edit_camera(self.selected)
    def _boundary(self):
        if self.selected:self.app.configure_boundary(self.selected)
    def _capture_zone(self):
        if self.selected:self.app.configure_capture_zone(self.selected)
    def _delete(self):
        if self.selected:self.app.delete_camera(self.selected);self.selected=None

    def update_preview(self):
        if not self.app.is_live_preview_enabled():
            clear_ctk_label_image(self.preview,text="AI ĐANG QUÉT NỀN\n\nBật “Xem live” trên thanh đầu để xem hình",text_color=MUTED)
            self.photo=None
            return
        worker=self.app.workers.get(self.selected)
        if not worker or not worker.thread or not worker.thread.is_alive():
            clear_ctk_label_image(self.preview,text="ĐANG KHỞI ĐỘNG CAMERA…",text_color=MUTED);self.photo=None
            return
        frame,_=worker.get_frame(True)
        if frame is None:
            clear_ctk_label_image(self.preview,text=f"{worker.status.upper()}\n\nĐang chờ khung hình đầu tiên…",text_color=MUTED);self.photo=None
            return
        w=max(500,self.preview.winfo_width()-4);h=max(320,self.preview.winfo_height()-4);fh,fw=frame.shape[:2];scale=min(w/fw,h/fh)
        frame=cv2.resize(frame,(int(fw*scale),int(fh*scale)),interpolation=cv2.INTER_AREA)
        img=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));new_photo=ctk.CTkImage(light_image=img,dark_image=img,size=img.size)
        old_photo=self.photo;self.preview.configure(image=new_photo,text="");self.photo=new_photo


class LookupPage(ctk.CTkFrame):
    def __init__(self,parent,app):
        super().__init__(parent,fg_color=BG);self.app=app;self.thumbs=[]
        header=ctk.CTkFrame(self,fg_color="transparent");header.pack(fill="x",padx=22,pady=(18,10))
        ctk.CTkLabel(header,text="Tra cứu AI",font=("Segoe UI",30,"bold"),text_color=TEXT).pack(anchor="w")
        ctk.CTkLabel(header,text="Lịch sử người, phương tiện và biển số nhận diện trên máy",font=("Segoe UI",14),text_color=MUTED).pack(anchor="w")
        self.category="all"
        self.filters=ctk.CTkSegmentedButton(self,values=["Tất cả","Người","Phương tiện","Biển số"],
                                             command=self.set_category,selected_color=BLUE)
        self.filters.pack(fill="x",padx=22,pady=(0,8));self.filters.set("Tất cả")
        search=ctk.CTkFrame(self,fg_color="transparent");search.pack(fill="x",padx=22,pady=8)
        self.query=ctk.CTkEntry(search,height=48,placeholder_text="⌕  Nhập biển số hoặc tên camera…",font=("Segoe UI",15));self.query.pack(side="left",fill="x",expand=True)
        self.query.bind("<KeyRelease>",lambda _e:self.refresh())
        ctk.CTkButton(search,text="Xuất CSV",width=110,height=48,fg_color=PANEL,command=app.export_csv).pack(side="left",padx=(10,0))
        self.count=ctk.CTkLabel(self,text="0 kết quả",font=("Segoe UI",17,"bold"),text_color=TEXT);self.count.pack(anchor="w",padx=22,pady=(8,4))
        self.rows=ctk.CTkScrollableFrame(self,fg_color=PANEL,corner_radius=18);self.rows.pack(fill="both",expand=True,padx=22,pady=(0,18))

    def set_category(self,value):
        self.category={"Tất cả":"all","Người":"person","Phương tiện":"vehicle","Biển số":"plate"}.get(value,"all")
        self.refresh()

    def refresh(self):
        rows=self.app.store.search_events(self.query.get(),self.category,150);self.count.configure(text=f"{len(rows)} kết quả")
        for child in self.rows.winfo_children():child.destroy()
        self.thumbs=[]
        for row in rows:
            source,rid,stamp,camera,label,event_count,conf,snapshot=row
            card=ctk.CTkFrame(self.rows,fg_color=PANEL_2,corner_radius=14,height=86);card.pack(fill="x",pady=4);card.pack_propagate(False)
            icon="◎" if source in ("plate","passage") else ("♙" if label=="Người" else "▣")
            img_label=ctk.CTkLabel(card,text=icon,width=105,fg_color="#0b1224",corner_radius=10);img_label.pack(side="left",fill="y",padx=6,pady=6)
            path=snapshot_path(snapshot)
            if path.exists():
                try:
                    img=Image.open(path);img.thumbnail((100,72));thumb=ctk.CTkImage(light_image=img,dark_image=img,size=img.size);self.thumbs.append(thumb);img_label.configure(image=thumb,text="")
                except Exception:pass
            info=ctk.CTkFrame(card,fg_color="transparent");info.pack(side="left",fill="both",expand=True,padx=8,pady=8)
            count_text=f"  •  {event_count} đối tượng" if source=="object" else ""
            ctk.CTkLabel(info,text=label+count_text,font=("Segoe UI",20,"bold"),text_color=TEXT).pack(anchor="w")
            ctk.CTkLabel(info,text=f"{stamp.replace('T',' ')}  •  {camera}",font=("Segoe UI",13),text_color=MUTED).pack(anchor="w")
            color=GREEN if conf>=.65 else AMBER
            ctk.CTkLabel(card,text=f"{conf:.0%}",text_color=color,font=("Segoe UI",15,"bold")).pack(side="left",padx=12)
            ctk.CTkButton(card,text="Xem",width=62,height=42,fg_color=CARD,
                          command=lambda s=source,r=rid:self.app.show_event(s,r)).pack(side="right",padx=10)


class SettingsPage(ctk.CTkScrollableFrame):
    def __init__(self,parent,app):
        super().__init__(parent,fg_color=BG,corner_radius=0);self.app=app
        ctk.CTkLabel(self,text="Cài đặt",font=("Segoe UI",30,"bold"),text_color=TEXT).pack(anchor="w",padx=22,pady=(18,12))
        panel=ctk.CTkFrame(self,fg_color=PANEL,corner_radius=18,border_width=1,border_color=BORDER);panel.pack(fill="x",padx=22,pady=8)
        items=[("Bộ nhận diện","YOLO11 người/xe + JunnDung YOLO11/CCT VN biển số"),("Tăng tốc","DirectML + lấy mẫu thích ứng 2–4 FPS"),("Ảnh sự kiện","Toàn cảnh và ảnh bao trọn xe"),("Chống trùng","Giữ dấu xe qua khoảng khuất tới 5 giây")]
        for title,value in items:
            row=ctk.CTkFrame(panel,fg_color="transparent");row.pack(fill="x",padx=18,pady=12)
            ctk.CTkLabel(row,text=title,font=("Segoe UI",15,"bold"),text_color=TEXT).pack(side="left")
            ctk.CTkLabel(row,text=value,font=("Segoe UI",14),text_color=MUTED).pack(side="right")
        identity=ctk.CTkFrame(panel,fg_color="transparent");identity.pack(fill="x",padx=18,pady=12)
        ctk.CTkLabel(identity,text="Tên ứng dụng",font=("Segoe UI",15,"bold"),text_color=TEXT,width=120,anchor="w").pack(side="left")
        self.app_name_var=tk.StringVar(value=app.app_name)
        name_entry=ctk.CTkEntry(identity,textvariable=self.app_name_var,height=40)
        name_entry.pack(side="left",fill="x",expand=True,padx=8)
        name_entry.bind("<Return>",lambda _event:app.change_app_name(self.app_name_var.get()))
        ctk.CTkButton(identity,text="Lưu tên",width=95,height=40,fg_color=BLUE,
                      command=lambda:app.change_app_name(self.app_name_var.get())).pack(side="left",padx=(4,0))
        storage=ctk.CTkFrame(panel,fg_color="transparent");storage.pack(fill="x",padx=18,pady=12)
        ctk.CTkLabel(storage,text="Thư mục lưu",font=("Segoe UI",15,"bold"),text_color=TEXT,width=120,anchor="w").pack(side="left")
        self.data_dir_var=tk.StringVar(value=str(DATA_DIR))
        ctk.CTkEntry(storage,textvariable=self.data_dir_var,height=40).pack(side="left",fill="x",expand=True,padx=8)
        ctk.CTkButton(storage,text="Chọn…",width=85,height=40,fg_color=PANEL_2,
                      command=lambda:app.choose_data_directory(self.data_dir_var)).pack(side="left",padx=4)
        ctk.CTkButton(storage,text="Áp dụng",width=95,height=40,fg_color="#a34716",
                      command=lambda:app.change_data_directory(self.data_dir_var.get())).pack(side="left",padx=(4,0))
        telegram=ctk.CTkFrame(self,fg_color=PANEL,corner_radius=18,border_width=1,border_color=BORDER)
        telegram.pack(fill="x",padx=22,pady=8)
        ctk.CTkLabel(telegram,text="Thông báo Telegram",font=("Segoe UI",18,"bold"),text_color=TEXT).pack(anchor="w",padx=18,pady=(14,8))
        self.telegram_enabled=tk.BooleanVar(value=bool(app.telegram_settings["enabled"]))
        self.telegram_token=tk.StringVar(value=app.telegram_settings["token"])
        self.telegram_chat=tk.StringVar(value=str(app.telegram_settings["chat_id"]))
        self.telegram_password=tk.StringVar()
        self.telegram_plate=tk.BooleanVar(value=bool(app.telegram_settings["notify_plate"]))
        self.telegram_vehicle=tk.BooleanVar(value=bool(app.telegram_settings["notify_vehicle"]))
        self.telegram_person=tk.BooleanVar(value=bool(app.telegram_settings["notify_person"]))
        connection=ctk.CTkFrame(telegram,fg_color="transparent");connection.pack(fill="x",padx=18,pady=6)
        ctk.CTkCheckBox(connection,text="Bật gửi Telegram",variable=self.telegram_enabled).pack(side="left")
        self.telegram_status=ctk.CTkLabel(connection,text="",text_color=MUTED);self.telegram_status.pack(side="right")
        token_row=ctk.CTkFrame(telegram,fg_color="transparent");token_row.pack(fill="x",padx=18,pady=6)
        ctk.CTkLabel(token_row,text="Bot Token",width=100,anchor="w").pack(side="left")
        self.telegram_token_entry=ctk.CTkEntry(token_row,textvariable=self.telegram_token,show="●",height=38)
        self.telegram_token_entry.pack(side="left",fill="x",expand=True,padx=8)
        ctk.CTkButton(token_row,text="Hiện/ẩn",width=75,fg_color=PANEL_2,
                      command=lambda:self.telegram_token_entry.configure(show="" if self.telegram_token_entry.cget("show") else "●")).pack(side="left")
        chat_row=ctk.CTkFrame(telegram,fg_color="transparent");chat_row.pack(fill="x",padx=18,pady=6)
        ctk.CTkLabel(chat_row,text="Chat ID",width=100,anchor="w").pack(side="left")
        ctk.CTkEntry(chat_row,textvariable=self.telegram_chat,height=38).pack(side="left",fill="x",expand=True,padx=8)
        password_row=ctk.CTkFrame(telegram,fg_color="transparent");password_row.pack(fill="x",padx=18,pady=6)
        ctk.CTkLabel(password_row,text="Mật khẩu bot",width=100,anchor="w").pack(side="left")
        ctk.CTkEntry(password_row,textvariable=self.telegram_password,show="●",height=38,
                     placeholder_text="Nhập mật khẩu mới để bật hoặc đổi quyền truy cập").pack(side="left",fill="x",expand=True,padx=8)
        self.telegram_access_status=ctk.CTkLabel(password_row,text="",text_color=MUTED)
        self.telegram_access_status.pack(side="right")
        self.telegram_access_status.configure(text="Đã bật mật khẩu" if app.telegram_settings["access_verifier"] else "Chưa đặt mật khẩu")
        alerts=ctk.CTkFrame(telegram,fg_color="transparent");alerts.pack(fill="x",padx=18,pady=8)
        ctk.CTkLabel(alerts,text="Gửi khi:",width=100,anchor="w").pack(side="left")
        ctk.CTkCheckBox(alerts,text="Biển số",variable=self.telegram_plate).pack(side="left",padx=8)
        ctk.CTkCheckBox(alerts,text="Phương tiện",variable=self.telegram_vehicle).pack(side="left",padx=8)
        ctk.CTkCheckBox(alerts,text="Người",variable=self.telegram_person).pack(side="left",padx=8)
        tg_actions=ctk.CTkFrame(telegram,fg_color="transparent");tg_actions.pack(fill="x",padx=18,pady=(4,14))
        ctk.CTkButton(tg_actions,text="Lưu Telegram",fg_color=BLUE,command=lambda:app.save_telegram(self)).pack(side="left",padx=(0,8))
        ctk.CTkButton(tg_actions,text="Kiểm tra kết nối",fg_color=PANEL_2,command=lambda:app.test_telegram(self)).pack(side="left")
        actions=ctk.CTkFrame(self,fg_color="transparent");actions.pack(fill="x",padx=22,pady=8)
        ctk.CTkButton(actions,text="Mở thư mục ảnh",fg_color=BLUE,command=lambda:os.startfile(SNAPSHOT_DIR)).pack(side="left",padx=(0,8))
        ctk.CTkButton(actions,text="Xuất CSV",fg_color=PANEL,command=app.export_csv).pack(side="left")


class EventDetail(ctk.CTkToplevel):
    def __init__(self,parent,row):
        super().__init__(parent);self.title("Chi tiết sự kiện");self.configure(fg_color=BG);self.photo=None
        win_w=min(760,max(620,self.winfo_screenwidth()-80));win_h=min(820,max(650,self.winfo_screenheight()-120))
        pos_x=max(20,(self.winfo_screenwidth()-win_w)//2);pos_y=max(20,(self.winfo_screenheight()-win_h)//2-15)
        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}");self.minsize(620,650)
        source,rid,stamp,camera,camera_id,label,event_count,conf,snapshot,started_at,ended_at=row
        head=ctk.CTkFrame(self,fg_color="transparent");head.pack(fill="x",padx=22,pady=18)
        ctk.CTkLabel(head,text="←  Chi tiết sự kiện",font=("Segoe UI",25,"bold"),text_color=TEXT).pack(side="left")
        badge_color=GREEN if conf>=.65 else AMBER
        path=snapshot_path(snapshot)
        image_label=ctk.CTkLabel(self,text="Không có ảnh",fg_color="#090f20",corner_radius=18,height=480);image_label.pack(fill="both",expand=True,padx=22)
        if path.exists():
            img=Image.open(path);img.thumbnail((710,500));self.photo=ctk.CTkImage(light_image=img,dark_image=img,size=img.size);image_label.configure(image=self.photo,text="")
        panel=ctk.CTkFrame(self,fg_color=PANEL,corner_radius=18,border_width=1,border_color=BORDER);panel.pack(fill="x",padx=22,pady=16)
        kind={"plate":"Biển số","passage":"Phương tiện"}.get(source,"Sự kiện AI")
        ctk.CTkLabel(panel,text=f"{kind}  •  {camera}",font=("Segoe UI",15),text_color=CYAN).pack(anchor="w",padx=18,pady=(15,0))
        row1=ctk.CTkFrame(panel,fg_color="transparent");row1.pack(fill="x",padx=18,pady=6)
        title=label if source=="plate" else f"{label}  •  {event_count} đối tượng"
        ctk.CTkLabel(row1,text=title,font=("Segoe UI",32,"bold"),text_color=TEXT).pack(side="left")
        ctk.CTkLabel(row1,text=f"{conf:.0%}",font=("Segoe UI",19,"bold"),text_color=badge_color,fg_color=PANEL_2,corner_radius=10).pack(side="right",ipadx=12,ipady=8)
        ctk.CTkLabel(panel,text=stamp.replace("T"," "),font=("Segoe UI",16),text_color=MUTED).pack(anchor="w",padx=18,pady=(0,10))
        if source in ("object", "passage"):
            object_type, appearance = parent.store.get_appearance(rid)
            fields = APPEARANCE_FIELDS.get(object_type)
            if fields:
                attrs = ctk.CTkFrame(panel, fg_color=PANEL_2, corner_radius=10)
                attrs.pack(fill="x", padx=18, pady=(0, 12))
                if appearance is None:
                    description = "Chưa có dữ liệu đặc điểm cho sự kiện này."
                else:
                    values = [f"{title}: {appearance.get(key, 'Chưa rõ')}" for key, title in fields]
                    description = "   ·   ".join(values[:2])
                    if len(values) > 2:
                        description += "\n" + "   ·   ".join(values[2:])
                ctk.CTkLabel(attrs, text="Đặc điểm quan sát được", font=("Segoe UI", 14, "bold"),
                             text_color=CYAN).pack(anchor="w", padx=12, pady=(6,0))
                ctk.CTkLabel(attrs, text=description, justify="left", wraplength=500,
                             font=("Segoe UI", 14), text_color=TEXT).pack(anchor="w", padx=12, pady=(2,6))
        timing=ctk.CTkFrame(self,fg_color=PANEL,corner_radius=12);timing.pack(fill="x",padx=22,pady=(0,10))
        self.before_var=tk.StringVar(value="0");self.after_var=tk.StringVar(value="0" if started_at != ended_at else "5")
        ctk.CTkLabel(timing,text="Xem thêm trước sự kiện",text_color=MUTED).pack(side="left",padx=(14,6),pady=10)
        ctk.CTkOptionMenu(timing,values=["0","5","10","15","30","60"],variable=self.before_var,width=80).pack(side="left")
        ctk.CTkLabel(timing,text="giây   •   sau khi xe rời khung",text_color=MUTED).pack(side="left",padx=8)
        ctk.CTkOptionMenu(timing,values=["0","5","10","15","30","60"],variable=self.after_var,width=80).pack(side="left")
        ctk.CTkLabel(timing,text="giây",text_color=MUTED).pack(side="left",padx=(8,14))
        actions=ctk.CTkFrame(self,fg_color="transparent");actions.pack(fill="x",padx=22,pady=(0,8))
        ctk.CTkButton(actions,text="Xem từ lúc xuất hiện → rời khung",height=46,fg_color=BLUE,
                      command=lambda:parent.play_event(camera_id,started_at,ended_at,self.playback_status,
                                                       int(self.before_var.get()),int(self.after_var.get()))).pack(side="left",fill="x",expand=True,padx=(0,6))
        ctk.CTkButton(actions,text="Mở ảnh gốc",height=46,fg_color=PANEL,
                      command=lambda:os.startfile(path) if path.exists() else None).pack(side="left",fill="x",expand=True,padx=(6,0))
        self.playback_status=ctk.CTkLabel(self,text="Video luồng chính từ thẻ nhớ hoặc đầu ghi.",
                                          text_color=MUTED,font=("Segoe UI",13))
        self.playback_status.pack(pady=(0,14))
        # Windows occasionally places a newly-created Toplevel behind the maximized
        # dashboard. Raise it briefly as topmost, then return it to normal behavior.
        self.transient(parent);self.grab_set();self.lift();self.attributes("-topmost",True)
        self.after(250,lambda:(self.attributes("-topmost",False),self.lift(),self.focus_force()))


class Dashboard(ctk.CTk):
    def __init__(self):
        super().__init__();self.app_name=load_app_name();self.title(f"{self.app_name} — RTSP Plate Checker");self.geometry("1440x900");self.minsize(1100,720);self.configure(fg_color=BG)
        self.events=queue.Queue();self.store=Store();self.cameras={c.id:c for c in load_cameras()};self.workers={};self.analyzer=None;self.active="overview";self.last_stats=0;self.last_worker_check=0;self.manually_stopped=set()
        self.telegram_settings=load_telegram_settings(TELEGRAM_SETTINGS_FILE)
        self.telegram=TelegramNotifier(DATA_DIR, self.telegram_settings, self.cameras, ROOT / "telegram-cameras.json")
        self.live_preview_enabled=False
        self.preview_enabled=tk.BooleanVar(value=False)
        self._build();self.overview.rebuild_cameras();self.cameras_page.rebuild();self.lookup.refresh();self.show_page("overview")
        self.after(100,self.tick);self.after(700,self.start_all);self.protocol("WM_DELETE_WINDOW",self.close_app)

    def _build(self):
        header=ctk.CTkFrame(self,height=72,fg_color=PANEL_2,corner_radius=0);header.pack(fill="x");header.pack_propagate(False)
        self.app_name_label=ctk.CTkLabel(header,text=f"◢  {self.app_name}",font=("Segoe UI",23,"bold"),text_color=TEXT)
        self.app_name_label.pack(side="left",padx=24)
        self.header_status=ctk.CTkLabel(header,text="● Hệ thống sẵn sàng",text_color=GREEN,font=("Segoe UI",14));self.header_status.pack(side="right",padx=24)
        self.preview_switch=ctk.CTkSwitch(header,text="Xem live",variable=self.preview_enabled,onvalue=True,offvalue=False,
                                          progress_color=CYAN,command=self.toggle_preview)
        self.preview_switch.pack(side="right",padx=8)
        # Build the content first, but pack it only after the bottom navigation.
        # Otherwise a large camera preview can claim the full window and push
        # the navigation below the visible area.
        self.content=ctk.CTkFrame(self,fg_color=BG,corner_radius=0)
        self.pages={};self.overview=OverviewPage(self.content,self);self.cameras_page=CamerasPage(self.content,self);self.lookup=LookupPage(self.content,self);self.settings=SettingsPage(self.content,self)
        self.pages={"overview":self.overview,"cameras":self.cameras_page,"lookup":self.lookup,"settings":self.settings}
        nav=ctk.CTkFrame(self,height=72,fg_color=PANEL_2,corner_radius=0);nav.pack(side="bottom",fill="x");nav.pack_propagate(False);nav.grid_columnconfigure((0,1,2,3),weight=1)
        self.nav_buttons={}
        for i,(key,icon,title) in enumerate((("overview","⌂","Tổng quan"),("cameras","▣","Camera"),("lookup","⌕","Tra cứu"),("settings","⚙","Cài đặt"))):
            btn=ctk.CTkButton(nav,text=f"{icon}  {title}",font=("Segoe UI",16,"bold"),height=52,corner_radius=14,fg_color="transparent",hover_color=CARD,command=lambda k=key:self.show_page(k));btn.grid(row=0,column=i,sticky="ew",padx=8,pady=10);self.nav_buttons[key]=btn
        self.content.pack(side="top",fill="both",expand=True)

    def show_page(self,key):
        for p in self.pages.values():p.pack_forget()
        self.pages[key].pack(fill="both",expand=True);self.active=key
        for name,btn in self.nav_buttons.items():btn.configure(fg_color=BLUE if name==key else "transparent")
        if key=="lookup":self.lookup.refresh()
        if key=="cameras":self.cameras_page.rebuild()

    def tick(self):
        try:
            while True:
                event=self.events.get_nowait();kind=event[0]
                if kind=="system_status":self.header_status.configure(text="● "+event[1])
                elif kind=="camera_status":self.overview.refresh_stats();self.cameras_page.rebuild()
                elif kind=="detection":self.lookup.refresh();self.overview.refresh_stats();self.telegram.notify("plate",event[1],event[2],event[3])
                elif kind=="track_detection":
                    self.telegram.notify_passage(*event[1:])
                    if self.active == "lookup":
                        self.lookup.refresh()
                    self.overview.refresh_stats()
        except queue.Empty:pass
        try:
            if self.active=="overview":
                for cid,tile in self.overview.tiles.items():
                    worker=self.workers.get(cid);tile.update_status(worker.status if worker else "Đang dừng")
                    if worker and self.is_live_preview_enabled():
                        frame,_=worker.get_frame(True);tile.update_frame(frame)
                    elif not self.is_live_preview_enabled():tile.set_background_mode()
            elif self.active=="cameras":self.cameras_page.update_preview()
        except Exception as exc:
            # Never let a transient Tk/PIL render error terminate the recurring
            # UI update. Without this guard the switch can look ON while the
            # preview remains permanently on its previous background message.
            try:
                if self.active=="cameras":
                    clear_ctk_label_image(self.cameras_page.preview,text="Đang phục hồi bộ hiển thị live…",text_color=MUTED)
                    self.cameras_page.photo=None
                else:
                    for tile in self.overview.tiles.values():
                        clear_ctk_label_image(tile.image_label,text="Đang phục hồi hình…",text_color=MUTED)
                        tile.photo=None
            except Exception:
                pass
            self.header_status.configure(text=f"● Lỗi hiển thị live, đang thử lại: {exc}",text_color=AMBER)
        now=datetime.now().timestamp()
        if now-self.last_stats>2:self.overview.refresh_stats();self.last_stats=now
        # Camera threads normally reconnect internally. If one exits because of an
        # unexpected OpenCV/driver error, revive it without requiring a UI click.
        if now-self.last_worker_check>4:
            for cid,camera in self.cameras.items():
                worker=self.workers.get(cid)
                if camera.enabled and cid not in self.manually_stopped and (not worker or not worker.thread or not worker.thread.is_alive()):
                    self._start_worker(cid)
            self.last_worker_check=now
        self.after(140,self.tick)

    def save_cameras(self):CONFIG_FILE.write_text(json.dumps([asdict(c) for c in self.cameras.values()],ensure_ascii=False,indent=2),encoding="utf-8")
    def add_camera(self):
        d=CameraEditor(self);self.wait_window(d)
        if d.result:self.cameras[d.result.id]=d.result;self.save_cameras();self.overview.rebuild_cameras();self.cameras_page.rebuild()
    def edit_camera(self,cid):
        d=CameraEditor(self,self.cameras[cid]);self.wait_window(d)
        if d.result:
            if cid in self.workers:self.workers[cid].stop();self.workers.pop(cid,None)
            self.cameras[cid]=d.result;self.save_cameras();self.overview.rebuild_cameras();self.cameras_page.rebuild()
    def configure_boundary(self,cid):
        worker=self.workers.get(cid)
        frame,_=worker.get_frame(False) if worker else (None,0)
        if frame is None:
            messagebox.showwarning("Chưa có hình","Hãy bật camera và chờ có hình trước khi đặt ranh giới.");return
        dialog=BoundaryEditor(self,self.cameras[cid],frame);self.wait_window(dialog)
        if dialog.result is not None:
            self.cameras[cid].boundary=dialog.result or None;self.save_cameras()
            if self.analyzer:
                self.analyzer.object_tracks[cid].clear()
            messagebox.showinfo("Đã lưu","Đã cập nhật ranh giới. App chỉ chụp khi đối tượng đi qua đường này." if dialog.result else "Đã xóa ranh giới.")
    def configure_capture_zone(self, cid):
        camera = self.cameras[cid]
        worker = self.workers.get(cid)
        frame, _ = worker.get_frame(False) if worker else (None, 0)
        if frame is None:
            messagebox.showwarning("Chưa có hình", "Hãy bật camera và chờ có hình trước khi vẽ vùng.")
            return
        dialog = CaptureZoneEditor(self, camera, frame)
        self.wait_window(dialog)
        if dialog.result is not None:
            camera.capture_zone = dialog.result or None
            self.save_cameras()
            messagebox.showinfo("Vùng chụp ảnh",
                                "Đã lưu vùng chụp cho camera này." if dialog.result else "Đã xóa vùng chụp.")
    def delete_camera(self,cid):
        if not messagebox.askyesno("Xóa camera","Xóa camera này khỏi danh sách?"):return
        if cid in self.workers:self.workers[cid].stop();self.workers.pop(cid,None)
        self.cameras.pop(cid,None);self.save_cameras();self.overview.rebuild_cameras();self.cameras_page.rebuild()
    def _start_worker(self,cid):
        worker=self.workers.get(cid) or CameraWorker(self.cameras[cid],self.events);self.workers[cid]=worker;worker.start();self._ensure_analyzer()
    def start_camera(self,cid):
        self.manually_stopped.discard(cid);self._start_worker(cid)
    def stop_camera(self,cid):
        self.manually_stopped.add(cid)
        worker=self.workers.get(cid)
        if worker:worker.stop()
    def start_all(self):
        for cid,camera in self.cameras.items():
            if camera.enabled:self.start_camera(cid)
    def is_live_preview_enabled(self):
        return bool(self.live_preview_enabled)
    def toggle_preview(self):
        # Read the widget itself and copy it to a plain Python boolean. Some
        # CustomTkinter/Tk builds can briefly expose a stale BooleanVar value
        # after the switch has been toggled more than once.
        enabled=bool(self.preview_switch.get())
        self.live_preview_enabled=enabled
        self.preview_enabled.set(enabled)
        if enabled:
            # Turning the viewer on must also recover a camera that was stopped.
            # Preview and AI still share this one RTSP worker/connection.
            if self.active=="cameras" and self.cameras_page.selected:self.start_camera(self.cameras_page.selected)
            else:self.start_all()
            clear_ctk_label_image(self.cameras_page.preview,text="ĐANG KẾT NỐI CAMERA…",text_color=MUTED)
            self.cameras_page.photo=None
            mode="Đang bật xem live (AI dùng cùng một kết nối RTSP)"
        else:
            clear_ctk_label_image(self.cameras_page.preview,text="AI ĐANG QUÉT NỀN\n\nBật “Xem live” trên thanh đầu để xem hình",text_color=MUTED)
            self.cameras_page.photo=None
            mode="Quét nền: đã tắt render live để giảm tải"
        self.header_status.configure(text="● "+mode,text_color=GREEN)
        self.after(20,self.cameras_page.update_preview)
    def _ensure_analyzer(self):
        if not self.analyzer or not self.analyzer.thread or not self.analyzer.thread.is_alive():self.analyzer=Analyzer(self.workers,self.cameras,self.store,self.events);self.analyzer.start()
    def open_camera(self,cid):self.cameras_page.select(cid);self.show_page("cameras")
    def open_lookup(self,category="all"):
        labels={"all":"Tất cả","person":"Người","vehicle":"Phương tiện","plate":"Biển số"}
        self.lookup.filters.set(labels.get(category,"Tất cả"));self.lookup.category=category
        self.show_page("lookup");self.lookup.refresh()
    def show_event(self,source,rid):
        row=self.store.get_event(source,rid)
        if row:EventDetail(self,row)
    def play_event(self,camera_id,started_at,ended_at,status_label,before_seconds=0,after_seconds=5):
        camera=self.cameras.get(camera_id)
        if not camera:
            status_label.configure(text="Không tìm thấy cấu hình camera.",text_color=RED);return
        status_label.configure(text=f"Đang tìm bản ghi {started_at.replace('T',' ')} → {ended_at.replace('T',' ')}…",text_color=AMBER)
        def done(ok,message):
            self.after(0,lambda:status_label.configure(text=message,text_color=GREEN if ok else RED))
        launch_playback(camera,started_at,ended_at,done,before_seconds,after_seconds)
    def choose_data_directory(self,target_var):
        selected=filedialog.askdirectory(title="Chọn thư mục lưu database và ảnh",initialdir=target_var.get() or str(DATA_DIR))
        if selected:target_var.set(selected)
    def change_app_name(self,value):
        value=(value or "").strip()
        if not value:
            messagebox.showwarning("Tên ứng dụng","Tên ứng dụng không được để trống.");return
        try:
            UI_SETTINGS_FILE.write_text(json.dumps({"app_name":value},ensure_ascii=False,indent=2),encoding="utf-8")
            self.app_name=value;self.app_name_label.configure(text=f"◢  {value}");self.title(f"{value} — RTSP Plate Checker")
            messagebox.showinfo("Đã lưu",f"Tên ứng dụng đã đổi thành:\n{value}")
        except OSError as exc:
            messagebox.showerror("Không lưu được",f"Không thể lưu tên ứng dụng:\n{exc}")
    def _telegram_values(self,page):
        password=page.telegram_password.get().strip()
        verifier=self.telegram_settings["access_verifier"]
        if password:
            if not 8 <= len(password) <= 128 or password.startswith("/"):
                raise ValueError("Mật khẩu bot phải dài 8–128 ký tự và không bắt đầu bằng dấu /.")
            verifier=make_access_verifier(password)
        return {"enabled":bool(page.telegram_enabled.get()),
                "token":page.telegram_token.get().strip(),
                "chat_id":page.telegram_chat.get().strip(),
                "access_verifier":verifier,
                "notify_plate":bool(page.telegram_plate.get()),
                "notify_vehicle":bool(page.telegram_vehicle.get()),
                "notify_person":bool(page.telegram_person.get())}
    def save_telegram(self,page,show_message=True):
        try:
            settings=self._telegram_values(page)
            if settings["enabled"] and (not settings["token"] or not (settings["chat_id"] or settings["access_verifier"])):
                messagebox.showwarning("Telegram","Cần Bot Token và Chat ID hoặc mật khẩu bot trước khi bật gửi.");return False
            write_telegram_settings(TELEGRAM_SETTINGS_FILE,settings)
            self.telegram_settings=settings;self.telegram.configure(settings)
            page.telegram_password.set("")
            page.telegram_access_status.configure(text="Đã bật mật khẩu" if settings["access_verifier"] else "Chưa đặt mật khẩu")
            page.telegram_status.configure(text="● Đã lưu",text_color=GREEN)
            if show_message:messagebox.showinfo("Telegram","Đã lưu cấu hình Telegram.")
            return True
        except ValueError as exc:
            messagebox.showwarning("Telegram",str(exc));return False
        except OSError as exc:
            messagebox.showerror("Telegram",f"Không lưu được cấu hình:\n{exc}");return False
    def test_telegram(self,page):
        if not self.save_telegram(page,show_message=False):return
        if not self.telegram_settings["token"] or not self.telegram_settings["chat_id"]:
            messagebox.showwarning("Telegram","Hãy nhập Bot Token và Chat ID.");return
        page.telegram_status.configure(text="● Đang kiểm tra…",text_color=AMBER)
        def done(ok,message):
            self.after(0,lambda:(page.telegram_status.configure(text="● Kết nối thành công" if ok else "● Kết nối lỗi",
                                                                 text_color=GREEN if ok else RED),
                                 messagebox.showinfo("Telegram",message) if ok else messagebox.showerror("Telegram",message)))
        self.telegram.test_async(done)
    def change_data_directory(self,selected=None):
        selected=(selected or "").strip()
        if not selected:selected=filedialog.askdirectory(title="Chọn thư mục lưu database và ảnh",initialdir=str(DATA_DIR))
        if not selected:return
        target=Path(selected).resolve()
        if target==DATA_DIR.resolve():
            messagebox.showinfo("Thư mục lưu","Đây đã là thư mục đang sử dụng.");return
        try:
            target.mkdir(parents=True,exist_ok=True)
            destination=sqlite3.connect(target/'detections.db')
            with self.store.lock:self.store.db.backup(destination)
            destination.close()
            if SNAPSHOT_DIR.exists():shutil.copytree(SNAPSHOT_DIR,target/'snapshots',dirs_exist_ok=True)
            DATA_SETTINGS_FILE.write_text(json.dumps({"data_dir":str(target)},ensure_ascii=False,indent=2),encoding="utf-8")
            messagebox.showinfo("Đã chuyển dữ liệu",f"Database và ảnh đã được sao chép sang:\n{target}\n\nApp sẽ khởi động lại để áp dụng.")
            subprocess.Popen(["cmd.exe","/c",str(ROOT/'start.cmd')],cwd=str(ROOT),
                             creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            self.close_app()
        except Exception as exc:
            messagebox.showerror("Không chuyển được",f"Không thể dùng thư mục đã chọn:\n{exc}")
    def export_csv(self):
        path=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV","*.csv")])
        if path:self.store.export_csv(path);messagebox.showinfo("Hoàn tất","Đã xuất file CSV.")
    def close_app(self):
        if self.analyzer:self.analyzer.stop()
        self.telegram.close()
        for w in self.workers.values():w.stop()
        self.after(300,self.destroy)


if __name__=="__main__":Dashboard().mainloop()
