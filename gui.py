"""Dark-mode customtkinter desktop GUI for Pixmel."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

import customtkinter as ctk
from PIL import Image

from audio_engine import WAVEFORM_PLUCK, WAVEFORMS, AudioEngine
from image_to_midi import (
    EDGE_METHOD_OPENCV,
    EDGE_METHOD_SOBEL,
    EDGE_METHODS,
    NOTE_NAMES,
    SCALES,
    ConversionConfig,
    ConversionResult,
    export_midi,
    image_to_notes,
    is_opencv_available,
    load_image,
    midi_note_name,
)

# Theme palette (FL Studio-inspired dark slate)
BG_APP = "#181a1f"
BG_PANEL = "#21252b"
BG_CANVAS = "#1c2026"
ROW_DARK = "#171a1f"
GRID_LINE = "#282d36"
GRID_BEAT = "#343b46"
GRID_BAR = "#495261"
PLAYHEAD_COLOR = "#ffb84d"
TEXT_MUTED = "#8c95a6"
ACCENT_BLUE = "#3b82f6"
ACCENT_GREEN = "#22c55e"
ACCENT_RED = "#ef4444"

BLACK_KEY_INDICES = {1, 3, 6, 8, 10}


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


class SettingsDialog(ctk.CTkToplevel):
    """Advanced Settings dialog for selecting edge detection backend & parameters."""

    def __init__(self, master: PixmelApp) -> None:
        super().__init__(master)
        self._app = master
        self.title("Pixmel — Settings")
        self.geometry("460x400")
        self.minsize(440, 380)
        self.resizable(False, False)
        self.configure(fg_color=BG_PANEL)
        self.transient(master)
        self.grab_set()

        # Pack button row first at the bottom so it can never be clipped
        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(side="bottom", fill="x", padx=20, pady=(6, 18))
        ctk.CTkButton(
            btn_row,
            text="Reset All Defaults",
            fg_color="#374151",
            hover_color="#4b5563",
            width=136,
            command=self._reset_defaults,
        ).pack(side="left")
        ctk.CTkButton(
            btn_row,
            text="Apply",
            fg_color=ACCENT_BLUE,
            width=96,
            command=self._apply,
        ).pack(side="right")
        ctk.CTkButton(
            btn_row,
            text="Cancel",
            fg_color="#374151",
            hover_color="#4b5563",
            width=84,
            command=self.destroy,
        ).pack(side="right", padx=(0, 8))

        pad = {"padx": 20, "pady": (12, 4)}

        ctk.CTkLabel(
            self,
            text="Advanced Settings",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).pack(anchor="w", padx=20, pady=(18, 6))

        ctk.CTkLabel(
            self,
            text="Edge Detection Engine",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", **pad)

        self.edge_method_var = ctk.StringVar(value=master.config.edge_method)
        self.edge_menu = ctk.CTkOptionMenu(
            self,
            values=list(EDGE_METHODS),
            variable=self.edge_method_var,
            command=self._on_method_change,
            width=360,
        )
        self.edge_menu.pack(anchor="w", padx=20, pady=(2, 6))

        cv_status = (
            "OpenCV (cv2) detected and ready."
            if is_opencv_available()
            else "OpenCV not installed (optional). Run: pip install opencv-python\n"
            "If selected without OpenCV, Pixmel falls back to NumPy Sobel."
        )
        self.cv_status_label = ctk.CTkLabel(
            self,
            text=cv_status,
            text_color=ACCENT_GREEN if is_opencv_available() else TEXT_MUTED,
            font=ctk.CTkFont(size=11),
            justify="left",
        )
        self.cv_status_label.pack(anchor="w", padx=20, pady=(0, 10))

        # Canny threshold controls
        canny_frame = ctk.CTkFrame(self, fg_color=BG_APP, corner_radius=8)
        canny_frame.pack(fill="x", padx=20, pady=(4, 12))

        self.canny_low_var = ctk.IntVar(value=master.config.canny_low)
        self.canny_high_var = ctk.IntVar(value=master.config.canny_high)

        self.low_label = ctk.CTkLabel(
            canny_frame,
            text=f"OpenCV Canny Low Threshold: {self.canny_low_var.get()}",
            font=ctk.CTkFont(size=12),
        )
        self.low_label.pack(anchor="w", padx=12, pady=(10, 0))
        self.low_slider = ctk.CTkSlider(
            canny_frame,
            from_=10,
            to=240,
            number_of_steps=230,
            command=self._on_low_slider,
        )
        self.low_slider.set(self.canny_low_var.get())
        self.low_slider.pack(fill="x", padx=12, pady=(2, 6))

        self.high_label = ctk.CTkLabel(
            canny_frame,
            text=f"OpenCV Canny High Threshold: {self.canny_high_var.get()}",
            font=ctk.CTkFont(size=12),
        )
        self.high_label.pack(anchor="w", padx=12, pady=(2, 0))
        self.high_slider = ctk.CTkSlider(
            canny_frame,
            from_=20,
            to=255,
            number_of_steps=235,
            command=self._on_high_slider,
        )
        self.high_slider.set(self.canny_high_var.get())
        self.high_slider.pack(fill="x", padx=12, pady=(2, 12))

        self._update_canny_enabled()

    def _on_method_change(self, value: str) -> None:
        if value == EDGE_METHOD_OPENCV and not is_opencv_available():
            messagebox.showwarning(
                "OpenCV Not Installed",
                "OpenCV (opencv-python) is not installed in this environment.\n\n"
                "Install it with:\n"
                "  .venv/bin/pip install opencv-python\n\n"
                "Then restart Pixmel to enable OpenCV Canny edge detection.\n"
                "Keeping NumPy Sobel (Default) for now.",
                parent=self,
            )
            self.edge_method_var.set(EDGE_METHOD_SOBEL)
        else:
            # Apply immediately so closing the dialog keeps the user's choice.
            self._app.config.edge_method = self.edge_method_var.get()
            self._app.refresh_edge_badge()
            self._app.schedule_reconvert(delay_ms=10)
        self._update_canny_enabled()

    def _update_canny_enabled(self) -> None:
        state = (
            "normal"
            if self.edge_method_var.get() == EDGE_METHOD_OPENCV
            else "disabled"
        )
        self.low_slider.configure(state=state)
        self.high_slider.configure(state=state)

    def _on_low_slider(self, value: float) -> None:
        v = int(round(value))
        self.canny_low_var.set(v)
        self.low_label.configure(text=f"OpenCV Canny Low Threshold: {v}")

    def _on_high_slider(self, value: float) -> None:
        v = int(round(value))
        self.canny_high_var.set(v)
        self.high_label.configure(text=f"OpenCV Canny High Threshold: {v}")

    def _reset_defaults(self) -> None:
        self._app.reset_to_defaults()
        defaults = self._app.config
        self.edge_method_var.set(defaults.edge_method)
        self.canny_low_var.set(defaults.canny_low)
        self.canny_high_var.set(defaults.canny_high)
        self.low_slider.set(defaults.canny_low)
        self.high_slider.set(defaults.canny_high)
        self.low_label.configure(text=f"OpenCV Canny Low Threshold: {defaults.canny_low}")
        self.high_label.configure(text=f"OpenCV Canny High Threshold: {defaults.canny_high}")
        self._update_canny_enabled()

    def _apply(self) -> None:
        selected = self.edge_method_var.get()
        if selected == EDGE_METHOD_OPENCV and not is_opencv_available():
            messagebox.showwarning(
                "OpenCV Not Installed",
                "OpenCV (opencv-python) is not installed in this environment.\n\n"
                "Install it with:\n"
                "  .venv/bin/pip install opencv-python\n\n"
                "Then restart Pixmel to enable OpenCV Canny edge detection.\n"
                "Keeping NumPy Sobel (Default) for now.",
                parent=self,
            )
            self.edge_method_var.set(EDGE_METHOD_SOBEL)
            self._update_canny_enabled()
            return

        self._app.config.edge_method = selected
        self._app.config.canny_low = self.canny_low_var.get()
        self._app.config.canny_high = max(
            self.canny_low_var.get() + 1, self.canny_high_var.get()
        )
        self._app.refresh_edge_badge()
        self._app.schedule_reconvert(delay_ms=10)
        self.destroy()


class PixmelApp(ctk.CTk):
    """Main desktop window for Pixmel."""

    def __init__(self) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        super().__init__()

        self.title("Pixmel — Image to Music Piano Roll")
        self.geometry("1280x780")
        self.minsize(980, 620)
        self.configure(fg_color=BG_APP)

        self.config = ConversionConfig()
        self.audio = AudioEngine()
        self.audio.set_waveform(WAVEFORM_PLUCK)

        self._image: Optional[Image.Image] = None
        self._image_path: Optional[Path] = None
        self._result: Optional[ConversionResult] = None

        self._reconvert_job: Optional[str] = None
        self._playhead_job: Optional[str] = None
        self._playhead_line_id: Optional[int] = None
        self._settings_dialog: Optional[SettingsDialog] = None

        self._build_layout()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._update_playhead_loop()

    def _build_layout(self) -> None:
        # Top transport toolbar
        toolbar = ctk.CTkFrame(self, fg_color=BG_PANEL, height=58, corner_radius=0)
        toolbar.pack(fill="x", side="top")
        toolbar.pack_propagate(False)

        ctk.CTkLabel(
            toolbar,
            text="Pixmel",
            font=ctk.CTkFont(size=20, weight="bold"),
        ).pack(side="left", padx=(18, 16))

        ctk.CTkButton(
            toolbar,
            text="Load Image",
            width=120,
            command=self._on_load_image,
        ).pack(side="left", padx=6)

        self.play_btn = ctk.CTkButton(
            toolbar,
            text="Play",
            width=96,
            fg_color=ACCENT_GREEN,
            hover_color="#16a34a",
            command=self._on_toggle_play,
        )
        self.play_btn.pack(side="left", padx=6)

        ctk.CTkButton(
            toolbar,
            text="Export .mid",
            width=116,
            fg_color="#4f46e5",
            hover_color="#4338ca",
            command=self._on_export_midi,
        ).pack(side="left", padx=6)

        ctk.CTkButton(
            toolbar,
            text="Settings",
            width=92,
            fg_color="#374151",
            hover_color="#4b5563",
            command=self._on_open_settings,
        ).pack(side="right", padx=(6, 18))

        self.status_label = ctk.CTkLabel(
            toolbar,
            text="Load an image (PNG, JPG, WEBP) to generate a Piano Roll.",
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(size=12),
        )
        self.status_label.pack(side="left", padx=14)

        # Main split area
        body = ctk.CTkFrame(self, fg_color=BG_APP, corner_radius=0)
        body.pack(fill="both", expand=True)

        # Controls sidebar (right side, scrollable for smaller displays)
        sidebar = ctk.CTkScrollableFrame(
            body, width=290, fg_color=BG_PANEL, corner_radius=0
        )
        sidebar.pack(side="right", fill="y", padx=(1, 0))

        self._build_sidebar(sidebar)
        self._enable_mousewheel_scroll(sidebar)

        # Piano Roll canvas area
        canvas_container = ctk.CTkFrame(body, fg_color=BG_CANVAS, corner_radius=0)
        canvas_container.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(
            canvas_container,
            bg=BG_CANVAS,
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self.canvas.bind("<Configure>", lambda _e: self._draw_piano_roll())

    def _build_sidebar(self, parent: ctk.CTkScrollableFrame) -> None:
        def section(title: str) -> None:
            ctk.CTkLabel(
                parent,
                text=title,
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color="#e5e7eb",
            ).pack(anchor="w", padx=14, pady=(14, 4))

        section("Grid & Timing")

        self.width_label, self.width_slider = self._add_slider(
            parent,
            "Grid Width",
            16,
            128,
            self.config.grid_width,
            lambda v: self._set_int_config("grid_width", v, self.width_label, "Grid Width"),
        )
        self.height_label, self.height_slider = self._add_slider(
            parent,
            "Grid Height",
            12,
            88,
            self.config.grid_height,
            lambda v: self._set_int_config("grid_height", v, self.height_label, "Grid Height"),
        )
        self.bpm_label, self.bpm_slider = self._add_slider(
            parent,
            "BPM",
            60,
            240,
            int(self.config.bpm),
            self._on_bpm_change,
        )
        self.base_note_label, self.base_note_slider = self._add_slider(
            parent,
            f"Base Note ({midi_note_name(self.config.base_midi_note)})",
            12,
            72,
            self.config.base_midi_note,
            self._on_base_note_change,
            custom_label=True,
        )

        section("Image Thresholding")

        self.thresh_label, self.thresh_slider = self._add_slider(
            parent,
            "Threshold",
            0,
            255,
            self.config.threshold,
            lambda v: self._set_int_config("threshold", v, self.thresh_label, "Threshold"),
        )

        self.velocity_switch = ctk.CTkSwitch(
            parent,
            text="Brightness → Velocity",
            command=self._on_toggle_change,
        )
        self.velocity_switch.select()
        self.velocity_switch.pack(anchor="w", padx=14, pady=(6, 4))

        section("Musicality Filters")

        ctk.CTkLabel(parent, text="Scale", font=ctk.CTkFont(size=12)).pack(
            anchor="w", padx=14, pady=(4, 0)
        )
        self.scale_var = ctk.StringVar(value=self.config.scale)
        ctk.CTkOptionMenu(
            parent,
            values=list(SCALES.keys()),
            variable=self.scale_var,
            command=lambda _v: self._on_toggle_change(),
        ).pack(fill="x", padx=14, pady=(2, 6))

        ctk.CTkLabel(parent, text="Root Note", font=ctk.CTkFont(size=12)).pack(
            anchor="w", padx=14, pady=(2, 0)
        )
        self.root_var = ctk.StringVar(value=NOTE_NAMES[self.config.root_note])
        ctk.CTkOptionMenu(
            parent,
            values=list(NOTE_NAMES),
            variable=self.root_var,
            command=lambda _v: self._on_toggle_change(),
        ).pack(fill="x", padx=14, pady=(2, 8))

        self.edge_switch = ctk.CTkSwitch(
            parent,
            text="Edge Detection Mode",
            command=self._on_toggle_change,
        )
        self.edge_switch.pack(anchor="w", padx=14, pady=5)

        self.edge_badge = ctk.CTkLabel(
            parent,
            text="",
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(size=11),
        )
        self.edge_badge.pack(anchor="w", padx=36, pady=(0, 4))
        self.refresh_edge_badge()

        self.merge_switch = ctk.CTkSwitch(
            parent,
            text="Merge Horizontal Runs",
            command=self._on_toggle_change,
        )
        self.merge_switch.select()
        self.merge_switch.pack(anchor="w", padx=14, pady=5)

        self.color_switch = ctk.CTkSwitch(
            parent,
            text="FL 16-Color Channels",
            command=self._on_toggle_change,
        )
        self.color_switch.select()
        self.color_switch.pack(anchor="w", padx=14, pady=5)

        section("Audio Playback")

        ctk.CTkLabel(parent, text="Waveform", font=ctk.CTkFont(size=12)).pack(
            anchor="w", padx=14, pady=(4, 0)
        )
        self.waveform_var = ctk.StringVar(value=WAVEFORM_PLUCK)
        ctk.CTkOptionMenu(
            parent,
            values=list(WAVEFORMS),
            variable=self.waveform_var,
            command=self._on_waveform_change,
        ).pack(fill="x", padx=14, pady=(2, 8))

        self.loop_switch = ctk.CTkSwitch(
            parent,
            text="Loop Playback",
            command=lambda: self.audio.set_loop(bool(self.loop_switch.get())),
        )
        self.loop_switch.select()
        self.loop_switch.pack(anchor="w", padx=14, pady=(2, 12))

        ctk.CTkButton(
            parent,
            text="Reset to Defaults",
            fg_color="#374151",
            hover_color="#4b5563",
            command=self.reset_to_defaults,
        ).pack(fill="x", padx=14, pady=(6, 18))

    def _add_slider(
        self,
        parent: ctk.CTkScrollableFrame,
        label_text: str,
        min_val: int,
        max_val: int,
        initial: int,
        command: object,
        custom_label: bool = False,
    ) -> tuple[ctk.CTkLabel, ctk.CTkSlider]:
        text = label_text if custom_label else f"{label_text}: {initial}"
        lbl = ctk.CTkLabel(parent, text=text, font=ctk.CTkFont(size=12))
        lbl.pack(anchor="w", padx=14, pady=(4, 0))
        slider = ctk.CTkSlider(
            parent,
            from_=min_val,
            to=max_val,
            number_of_steps=max_val - min_val,
            command=command,
        )
        slider.set(initial)
        slider.pack(fill="x", padx=14, pady=(2, 4))
        return lbl, slider

    def reset_to_defaults(self) -> None:
        """Reset all conversion, audio, and edge-detection settings to defaults."""
        self.config = ConversionConfig()

        # Sliders & labels
        self.width_slider.set(self.config.grid_width)
        self.width_label.configure(text=f"Grid Width: {self.config.grid_width}")

        self.height_slider.set(self.config.grid_height)
        self.height_label.configure(text=f"Grid Height: {self.config.grid_height}")

        bpm_int = int(round(self.config.bpm))
        self.bpm_slider.set(bpm_int)
        self.bpm_label.configure(text=f"BPM: {bpm_int}")
        self.audio.set_bpm(float(bpm_int))

        self.base_note_slider.set(self.config.base_midi_note)
        self.base_note_label.configure(
            text=f"Base Note ({midi_note_name(self.config.base_midi_note)})"
        )

        self.thresh_slider.set(self.config.threshold)
        self.thresh_label.configure(text=f"Threshold: {self.config.threshold}")

        # Dropdowns
        self.scale_var.set(self.config.scale)
        self.root_var.set(NOTE_NAMES[self.config.root_note])
        self.waveform_var.set(WAVEFORM_PLUCK)
        self.audio.set_waveform(WAVEFORM_PLUCK)

        # Switches
        def set_switch(switch: ctk.CTkSwitch, enabled: bool) -> None:
            if enabled:
                switch.select()
            else:
                switch.deselect()

        set_switch(self.velocity_switch, self.config.use_velocity)
        set_switch(self.edge_switch, self.config.edge_detection)
        set_switch(self.merge_switch, self.config.merge_runs)
        set_switch(self.color_switch, self.config.color_quantize)
        set_switch(self.loop_switch, True)
        self.audio.set_loop(True)

        self.refresh_edge_badge()
        if self._image is not None:
            self.schedule_reconvert(delay_ms=10)
        else:
            self.status_label.configure(
                text="Settings reset to defaults.", text_color=TEXT_MUTED
            )

    def _enable_mousewheel_scroll(self, scroll_frame: ctk.CTkScrollableFrame) -> None:
        """Bind mouse-wheel and Tk 9+ macOS trackpad (<TouchpadScroll>) scrolling."""
        canvas = getattr(scroll_frame, "_parent_canvas", None)
        if canvas is None:
            return

        # Smooth pixel-level scrolling for macOS trackpad
        try:
            canvas.configure(yscrollincrement=1)
        except Exception:
            pass

        def _pointer_in_sidebar() -> bool:
            px, py = self.winfo_pointerxy()
            sx = canvas.winfo_rootx()
            sy = canvas.winfo_rooty()
            sw = canvas.winfo_width()
            sh = canvas.winfo_height()
            return sx <= px <= sx + sw and sy <= py <= sy + sh

        def _scroll_pixels(pixels: int) -> None:
            if pixels == 0:
                return
            if canvas.yview() == (0.0, 1.0):
                return
            canvas.yview_scroll(pixels, "units")

        def _on_mousewheel(event: tk.Event) -> None:
            if not _pointer_in_sidebar():
                return
            delta = getattr(event, "delta", 0)
            if delta == 0:
                return
            if abs(delta) >= 120:
                _scroll_pixels(int(-delta / 120) * 28)
            else:
                _scroll_pixels(int(-delta * 10))

        def _on_touchpad_scroll(event: tk.Event) -> None:
            if not _pointer_in_sidebar():
                return
            raw_delta = getattr(event, "delta", 0)
            if not raw_delta:
                return
            # Tk 9 packs signed 16-bit (dx, dy) into event.delta: high 16 = dx, low 16 = dy
            dy = raw_delta & 0xFFFF
            if dy & 0x8000:
                dy -= 0x10000
            if dy == 0:
                return
            _scroll_pixels(-dy)

        def _on_linux_up(_event: tk.Event) -> None:
            if _pointer_in_sidebar():
                _scroll_pixels(-28)

        def _on_linux_down(_event: tk.Event) -> None:
            if _pointer_in_sidebar():
                _scroll_pixels(28)

        self.bind_all("<MouseWheel>", _on_mousewheel, add="+")
        self.bind_all("<Button-4>", _on_linux_up, add="+")
        self.bind_all("<Button-5>", _on_linux_down, add="+")
        try:
            self.bind_all("<TouchpadScroll>", _on_touchpad_scroll, add="+")
        except tk.TclError:
            # Older Tk (< 9.0) does not define <TouchpadScroll>.
            pass

    def _update_threshold_state(self) -> None:
        using_canny = (
            self.config.edge_detection
            and self.config.edge_method == EDGE_METHOD_OPENCV
            and is_opencv_available()
        )
        if using_canny:
            self.thresh_slider.configure(state="disabled")
            self.thresh_label.configure(
                text="Threshold (use Settings for Canny)",
                text_color=TEXT_MUTED,
            )
        else:
            self.thresh_slider.configure(state="normal")
            self.thresh_label.configure(
                text=f"Threshold: {self.config.threshold}",
                text_color=("gray10", "gray90"),
            )

    def refresh_edge_badge(self) -> None:
        if self.config.edge_method == EDGE_METHOD_OPENCV and is_opencv_available():
            self.edge_badge.configure(text="Engine: OpenCV Canny", text_color=ACCENT_GREEN)
        else:
            self.edge_badge.configure(text="Engine: NumPy Sobel", text_color=TEXT_MUTED)
        self._update_threshold_state()

    def _set_int_config(
        self, field: str, value: float, label: ctk.CTkLabel, prefix: str
    ) -> None:
        iv = int(round(value))
        setattr(self.config, field, iv)
        label.configure(text=f"{prefix}: {iv}")
        self.schedule_reconvert()

    def _on_bpm_change(self, value: float) -> None:
        bpm = int(round(value))
        self.config.bpm = float(bpm)
        self.bpm_label.configure(text=f"BPM: {bpm}")
        self.audio.set_bpm(float(bpm))

    def _on_base_note_change(self, value: float) -> None:
        midi_val = int(round(value))
        self.config.base_midi_note = midi_val
        self.base_note_label.configure(text=f"Base Note ({midi_note_name(midi_val)})")
        self.schedule_reconvert()

    def _on_waveform_change(self, value: str) -> None:
        self.audio.set_waveform(value)

    def _on_toggle_change(self) -> None:
        self.config.use_velocity = bool(self.velocity_switch.get())
        self.config.edge_detection = bool(self.edge_switch.get())
        self.config.merge_runs = bool(self.merge_switch.get())
        self.config.color_quantize = bool(self.color_switch.get())
        self.config.scale = self.scale_var.get()
        root_name = self.root_var.get()
        self.config.root_note = NOTE_NAMES.index(root_name) if root_name in NOTE_NAMES else 0
        self._update_threshold_state()
        self.schedule_reconvert(delay_ms=30)

    def _on_open_settings(self) -> None:
        if self._settings_dialog is not None and self._settings_dialog.winfo_exists():
            self._settings_dialog.focus()
            return
        self._settings_dialog = SettingsDialog(self)

    def _on_load_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.webp"),
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("WEBP", "*.webp"),
                ("All Files", "*.*"),
            ],
        )
        if not file_path:
            return
        try:
            self._image = load_image(file_path)
            self._image_path = Path(file_path)
        except Exception as exc:
            messagebox.showerror("Load Error", f"Could not load image:\n{exc}")
            return
        self._reconvert_now()

    def schedule_reconvert(self, delay_ms: int = 80) -> None:
        if self._reconvert_job is not None:
            self.after_cancel(self._reconvert_job)
        self._reconvert_job = self.after(delay_ms, self._reconvert_now)

    def _reconvert_now(self) -> None:
        self._reconvert_job = None
        if self._image is None:
            return
        try:
            result = image_to_notes(self._image, self.config)
        except Exception as exc:
            messagebox.showerror("Conversion Error", f"Failed to process image:\n{exc}")
            return

        self._result = result
        self.audio.set_sequence(result.notes, result.grid_width, self.config.bpm)
        self._draw_piano_roll()

        name = self._image_path.name if self._image_path else "Image"
        msg = (
            f"{name}  •  {len(result.notes)} notes  •  "
            f"{result.grid_width}×{result.grid_height}"
        )
        if result.warning:
            msg += f"  •  ⚠ {result.warning}"
        self.status_label.configure(text=msg, text_color="#e5e7eb" if not result.warning else PLAYHEAD_COLOR)

    def _on_toggle_play(self) -> None:
        if self.audio.is_playing:
            self.audio.stop()
            self.play_btn.configure(text="Play", fg_color=ACCENT_GREEN, hover_color="#16a34a")
            return

        if not self._result or not self._result.notes:
            messagebox.showinfo("Nothing to Play", "Load an image with visible notes first.")
            return

        if not self.audio.available:
            messagebox.showerror(
                "Audio Unavailable",
                "sounddevice is not installed or no audio device was found.\n"
                "Install it with: pip install sounddevice",
            )
            return

        try:
            self.audio.set_sequence(
                self._result.notes, self._result.grid_width, self.config.bpm
            )
            self.audio.start()
            self.play_btn.configure(text="Stop", fg_color=ACCENT_RED, hover_color="#dc2626")
        except Exception as exc:
            messagebox.showerror("Playback Error", f"Could not start audio:\n{exc}")

    def _on_export_midi(self) -> None:
        if not self._result or not self._result.notes:
            messagebox.showinfo("Nothing to Export", "Load an image with visible notes first.")
            return

        default_name = (
            f"{self._image_path.stem}.mid" if self._image_path else "pixmel_output.mid"
        )
        output_path = filedialog.asksaveasfilename(
            title="Export MIDI File",
            defaultextension=".mid",
            initialfile=default_name,
            filetypes=[("MIDI Files", "*.mid")],
        )
        if not output_path:
            return
        try:
            export_midi(self._result.notes, output_path, bpm=self.config.bpm)
            messagebox.showinfo(
                "Export Complete",
                f"Saved {len(self._result.notes)} notes to:\n{output_path}",
            )
        except Exception as exc:
            messagebox.showerror("Export Error", f"Could not export MIDI:\n{exc}")

    def _canvas_geometry(self) -> tuple[float, float, float, float, int, int]:
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        margin_left = 44.0
        margin_top = 18.0
        margin_right = 10.0
        margin_bottom = 10.0
        grid_w = max(1.0, cw - margin_left - margin_right)
        grid_h = max(1.0, ch - margin_top - margin_bottom)

        if self._result is not None:
            cols = self._result.grid_width
            min_p = self._result.min_pitch
            max_p = self._result.max_pitch
            rows = max(1, max_p - min_p + 1)
        else:
            cols = self.config.grid_width
            rows = self.config.grid_height
        return margin_left, margin_top, grid_w, grid_h, cols, rows

    def _draw_piano_roll(self) -> None:
        self.canvas.delete("all")
        self._playhead_line_id = None

        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())

        if self._result is None:
            self.canvas.create_text(
                cw / 2,
                ch / 2,
                text="Click 'Load Image' to transform an image into a Piano Roll.",
                fill=TEXT_MUTED,
                font=("Helvetica", 15),
            )
            return

        left, top, grid_w, grid_h, cols, rows = self._canvas_geometry()
        min_p = self._result.min_pitch
        max_p = self._result.max_pitch
        cell_w = grid_w / cols
        cell_h = grid_h / rows

        # Horizontal pitch lanes & subtle piano-key shading
        for pitch in range(min_p, max_p + 1):
            y0 = top + (max_p - pitch) * cell_h
            y1 = y0 + cell_h
            if (pitch % 12) in BLACK_KEY_INDICES:
                self.canvas.create_rectangle(
                    left, y0, left + grid_w, y1, fill=ROW_DARK, outline=""
                )
            line_color = GRID_BEAT if (pitch % 12 == 0) else GRID_LINE
            self.canvas.create_line(left, y1, left + grid_w, y1, fill=line_color)

            # Label C notes (octave markers)
            if pitch % 12 == 0 and cell_h >= 6:
                self.canvas.create_text(
                    left - 6,
                    (y0 + y1) / 2,
                    text=midi_note_name(pitch),
                    fill=TEXT_MUTED,
                    anchor="e",
                    font=("Helvetica", 9),
                )

        # Vertical step / beat / bar grid lines
        for x in range(cols + 1):
            px = left + x * cell_w
            if x % 16 == 0:
                color = GRID_BAR
                if x < cols:
                    self.canvas.create_text(
                        px + 3,
                        top - 8,
                        text=f"Bar {x // 16 + 1}",
                        fill=TEXT_MUTED,
                        anchor="w",
                        font=("Helvetica", 9),
                    )
            elif x % 4 == 0:
                color = GRID_BEAT
            else:
                color = GRID_LINE
            self.canvas.create_line(px, top, px, top + grid_h, fill=color)

        # Draw notes
        for note in self._result.notes:
            x0 = left + note.start_step * cell_w + 0.5
            x1 = left + (note.start_step + note.duration_steps) * cell_w - 0.5
            y0 = top + (max_p - note.pitch) * cell_h + 0.5
            y1 = y0 + cell_h - 1.0
            if x1 <= x0:
                x1 = x0 + 1.0
            if y1 <= y0:
                y1 = y0 + 1.0
            fill = _rgb_to_hex(note.rgb)
            self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="#101216")

        # Initial playhead bar
        self._playhead_line_id = self.canvas.create_line(
            left, top, left, top + grid_h, fill=PLAYHEAD_COLOR, width=2
        )

    def _update_playhead_loop(self) -> None:
        if self._result is not None and self._playhead_line_id is not None:
            left, top, grid_w, grid_h, cols, _rows = self._canvas_geometry()
            step = self.audio.get_current_step() if self.audio.is_playing else 0.0
            px = left + (step / max(1, cols)) * grid_w
            self.canvas.coords(self._playhead_line_id, px, top, px, top + grid_h)

        # Keep button label in sync if non-looping playback stopped itself.
        if not self.audio.is_playing and self.play_btn.cget("text") == "Stop":
            self.play_btn.configure(text="Play", fg_color=ACCENT_GREEN, hover_color="#16a34a")

        self._playhead_job = self.after(16, self._update_playhead_loop)

    def _on_close(self) -> None:
        if self._reconvert_job is not None:
            self.after_cancel(self._reconvert_job)
        if self._playhead_job is not None:
            self.after_cancel(self._playhead_job)
        self.audio.stop()
        self.destroy()
