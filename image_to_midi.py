"""Image-to-MIDI conversion pipeline for Pixmel.

Converts an input image (PNG, JPG, WEBP) into playable Piano Roll NoteEvents
and exports standard multi-channel MIDI (.mid) files compatible with FL Studio.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mido
import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore

    HAS_OPENCV = True
except ImportError:
    cv2 = None  # type: ignore
    HAS_OPENCV = False

# Standard FL Studio 16 Piano Roll note colors (MIDI channels 0-15 -> FL 1-16).
FL_STUDIO_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (128, 192, 128),  # 1: Classic FL green
    (112, 184, 152),  # 2: Mint / seafoam
    (96, 176, 184),   # 3: Cyan-teal
    (104, 160, 212),  # 4: Sky blue
    (120, 144, 224),  # 5: Periwinkle
    (148, 128, 220),  # 6: Lavender
    (184, 120, 208),  # 7: Orchid
    (216, 120, 180),  # 8: Rose
    (228, 124, 140),  # 9: Coral red
    (232, 144, 108),  # 10: Peach / orange
    (228, 176, 96),   # 11: Amber / gold
    (212, 204, 96),   # 12: Yellow
    (176, 212, 108),  # 13: Lime
    (140, 208, 148),  # 14: Sage
    (168, 168, 184),  # 15: Cool slate
    (216, 216, 224),  # 16: Soft white / silver
)

_FL_COLORS_ARRAY = np.array(FL_STUDIO_COLORS, dtype=np.float32)

NOTE_NAMES: Tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
)

SCALES: Dict[str, Tuple[int, ...]] = {
    "Chromatic": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    "Major": (0, 2, 4, 5, 7, 9, 11),
    "Minor": (0, 2, 3, 5, 7, 8, 10),
    "Minor Pentatonic": (0, 3, 5, 7, 10),
    "Major Pentatonic": (0, 2, 4, 7, 9),
}

EDGE_METHOD_SOBEL = "NumPy Sobel (Default)"
EDGE_METHOD_OPENCV = "OpenCV Canny (Advanced)"
EDGE_METHODS: Tuple[str, ...] = (EDGE_METHOD_SOBEL, EDGE_METHOD_OPENCV)

DEFAULT_CHANNEL_RGB: Tuple[int, int, int] = FL_STUDIO_COLORS[0]


@dataclass
class ConversionConfig:
    """User-configurable parameters for image-to-MIDI conversion."""

    grid_width: int = 64
    grid_height: int = 48
    bpm: float = 140.0
    threshold: int = 40
    use_velocity: bool = True
    edge_detection: bool = False
    edge_method: str = EDGE_METHOD_SOBEL
    canny_low: int = 60
    canny_high: int = 160
    merge_runs: bool = True
    color_quantize: bool = True
    scale: str = "Chromatic"
    root_note: int = 0  # 0=C .. 11=B
    base_midi_note: int = 36  # C2


@dataclass(frozen=True)
class NoteEvent:
    """A single note placed on the Piano Roll grid."""

    pitch: int
    channel: int
    start_step: int
    duration_steps: int
    velocity: int
    rgb: Tuple[int, int, int]


@dataclass
class ConversionResult:
    """Output of converting an image with a given ConversionConfig."""

    notes: List[NoteEvent]
    grid_width: int
    grid_height: int
    min_pitch: int
    max_pitch: int
    warning: Optional[str] = None


def midi_note_name(pitch: int) -> str:
    """Return a human-readable note name such as 'C4'."""
    pitch = max(0, min(127, int(pitch)))
    octave = (pitch // 12) - 1
    return f"{NOTE_NAMES[pitch % 12]}{octave}"


def is_opencv_available() -> bool:
    """Return True if opencv-python (cv2) is installed and importable."""
    return HAS_OPENCV


def load_image(path: str | Path) -> Image.Image:
    """Load an image file (PNG, JPG, WEBP) as an RGBA Pillow Image."""
    with Image.open(path) as img:
        return img.convert("RGBA")


def _compute_luminance(rgb: np.ndarray) -> np.ndarray:
    """Compute perceived luminance (0..255 float32) from an HxWx3 RGB array."""
    return (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    )


def _sobel_edges(luminance: np.ndarray) -> np.ndarray:
    """Compute normalized Sobel edge magnitude (0..255 float32) using NumPy."""
    padded = np.pad(luminance, pad_width=1, mode="edge")
    gx = (
        -padded[:-2, :-2] + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2] + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2] + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
        + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
    )
    magnitude = np.hypot(gx, gy)
    max_val = float(magnitude.max())
    if max_val > 0.0:
        magnitude = (magnitude / max_val) * 255.0
    return magnitude


def _opencv_canny_edges(
    luminance: np.ndarray, low_threshold: int, high_threshold: int
) -> np.ndarray:
    """Compute Canny edges (0 or 255 float32) using OpenCV."""
    gray = np.clip(luminance, 0, 255).astype(np.uint8)
    low = max(0, min(255, int(low_threshold)))
    high = max(low + 1 if low < 255 else 255, min(255, int(high_threshold)))
    edges = cv2.Canny(gray, low, high)  # type: ignore[union-attr]
    return edges.astype(np.float32)


def _nearest_fl_channel(rgb_array: np.ndarray) -> np.ndarray:
    """Map each RGB pixel to its nearest FL Studio 16-color channel (0..15).

    Uses perceptual redmean weighted RGB Euclidean distance.
    """
    h, w, _ = rgb_array.shape
    pixels = rgb_array.reshape(-1, 1, 3).astype(np.float32)  # (N, 1, 3)
    palette = _FL_COLORS_ARRAY.reshape(1, 16, 3)  # (1, 16, 3)

    diff = pixels - palette
    rmean = 0.5 * (pixels[:, :, 0] + palette[:, :, 0])
    dr = diff[:, :, 0]
    dg = diff[:, :, 1]
    db = diff[:, :, 2]

    dist_sq = (
        (2.0 + rmean / 256.0) * (dr * dr)
        + 4.0 * (dg * dg)
        + (2.0 + (255.0 - rmean) / 256.0) * (db * db)
    )
    channels = np.argmin(dist_sq, axis=1).astype(np.int32)
    return channels.reshape(h, w)


def quantize_pitch_to_scale(pitch: int, scale_name: str, root_note: int) -> int:
    """Snap a MIDI pitch to the nearest note in the chosen scale and root."""
    intervals = SCALES.get(scale_name, SCALES["Chromatic"])
    if len(intervals) == 12:
        return max(0, min(127, int(pitch)))

    root = int(root_note) % 12
    pitch_int = max(0, min(127, int(pitch)))

    best_pitch = pitch_int
    best_dist = 999
    for candidate in range(max(0, pitch_int - 6), min(127, pitch_int + 6) + 1):
        if ((candidate - root) % 12) in intervals:
            dist = abs(candidate - pitch_int)
            if dist < best_dist:
                best_dist = dist
                best_pitch = candidate
    return best_pitch


def _build_row_pitches(
    grid_height: int, base_midi_note: int, scale_name: str, root_note: int
) -> List[int]:
    """Map image row index (0=top/high, H-1=bottom/low) to quantized MIDI pitch."""
    pitches: List[int] = []
    for y in range(grid_height):
        inverted_y = (grid_height - 1) - y
        raw_pitch = base_midi_note + inverted_y
        pitches.append(quantize_pitch_to_scale(raw_pitch, scale_name, root_note))
    return pitches


def _merge_note_runs(notes: Sequence[NoteEvent]) -> List[NoteEvent]:
    """Merge contiguous active steps with the same (pitch, channel)."""
    if not notes:
        return []

    grouped: Dict[Tuple[int, int], List[NoteEvent]] = {}
    for note in notes:
        grouped.setdefault((note.pitch, note.channel), []).append(note)

    merged: List[NoteEvent] = []
    for (_, _), group in grouped.items():
        group.sort(key=lambda n: n.start_step)
        cur_start = group[0].start_step
        cur_end = group[0].start_step + group[0].duration_steps
        cur_vel = group[0].velocity
        cur_rgb = group[0].rgb

        for item in group[1:]:
            if item.start_step <= cur_end:
                cur_end = max(cur_end, item.start_step + item.duration_steps)
                cur_vel = max(cur_vel, item.velocity)
            else:
                merged.append(
                    NoteEvent(
                        pitch=group[0].pitch,
                        channel=group[0].channel,
                        start_step=cur_start,
                        duration_steps=cur_end - cur_start,
                        velocity=cur_vel,
                        rgb=cur_rgb,
                    )
                )
                cur_start = item.start_step
                cur_end = item.start_step + item.duration_steps
                cur_vel = item.velocity
                cur_rgb = item.rgb

        merged.append(
            NoteEvent(
                pitch=group[0].pitch,
                channel=group[0].channel,
                start_step=cur_start,
                duration_steps=cur_end - cur_start,
                velocity=cur_vel,
                rgb=cur_rgb,
            )
        )

    merged.sort(key=lambda n: (n.start_step, n.pitch, n.channel))
    return merged


def image_to_notes(image: Image.Image, config: ConversionConfig) -> ConversionResult:
    """Convert a Pillow image into a list of NoteEvents based on config."""
    width = max(1, int(config.grid_width))
    height = max(1, int(config.grid_height))
    threshold = max(0, min(255, int(config.threshold)))

    rgba = image.convert("RGBA").resize((width, height), Image.Resampling.LANCZOS)
    arr = np.asarray(rgba, dtype=np.uint8)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]

    luminance = _compute_luminance(rgb)
    warning: Optional[str] = None

    if config.edge_detection:
        if config.edge_method == EDGE_METHOD_OPENCV:
            if HAS_OPENCV:
                signal = _opencv_canny_edges(
                    luminance, config.canny_low, config.canny_high
                )
                active_mask = (alpha >= 128) & (signal > 0)
            else:
                warning = (
                    "OpenCV (opencv-python) is not installed; fell back to "
                    "NumPy Sobel edge detection."
                )
                signal = _sobel_edges(luminance)
                active_mask = (alpha >= 128) & (signal >= threshold)
        else:
            signal = _sobel_edges(luminance)
            active_mask = (alpha >= 128) & (signal >= threshold)
    else:
        signal = luminance
        active_mask = (alpha >= 128) & (signal >= threshold)

    if config.color_quantize:
        channels = _nearest_fl_channel(rgb)
    else:
        channels = np.zeros((height, width), dtype=np.int32)

    row_pitches = _build_row_pitches(
        height, config.base_midi_note, config.scale, config.root_note
    )

    # Deduplicate notes that collapse onto the same (pitch, channel, step)
    # after scale quantization, keeping the loudest pixel.
    cell_map: Dict[Tuple[int, int, int], NoteEvent] = {}
    ys, xs = np.nonzero(active_mask)

    for y, x in zip(ys.tolist(), xs.tolist()):
        pitch = row_pitches[y]
        ch = int(channels[y, x])
        if config.use_velocity:
            lum_norm = float(luminance[y, x]) / 255.0
            # Keep notes audible even when near the threshold.
            velocity = max(24, min(127, int(round(32 + lum_norm * 95))))
        else:
            velocity = 100

        note_rgb = FL_STUDIO_COLORS[ch] if config.color_quantize else DEFAULT_CHANNEL_RGB
        key = (x, pitch, ch)
        existing = cell_map.get(key)
        if existing is None or velocity > existing.velocity:
            cell_map[key] = NoteEvent(
                pitch=pitch,
                channel=ch,
                start_step=x,
                duration_steps=1,
                velocity=velocity,
                rgb=note_rgb,
            )

    notes = list(cell_map.values())
    if config.merge_runs:
        notes = _merge_note_runs(notes)
    else:
        notes.sort(key=lambda n: (n.start_step, n.pitch, n.channel))

    min_pitch = min(row_pitches) if row_pitches else config.base_midi_note
    max_pitch = max(row_pitches) if row_pitches else config.base_midi_note + height - 1

    return ConversionResult(
        notes=notes,
        grid_width=width,
        grid_height=height,
        min_pitch=min_pitch,
        max_pitch=max_pitch,
        warning=warning,
    )


def export_midi(
    notes: Sequence[NoteEvent],
    output_path: str | Path,
    bpm: float = 140.0,
    ticks_per_beat: int = 480,
) -> Path:
    """Export NoteEvents to a standard FL Studio-compatible multi-channel MIDI file."""
    path = Path(output_path)
    mid = mido.MidiFile(type=0, ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    track.append(mido.MetaMessage("track_name", name="Pixmel", time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(max(1.0, bpm)), time=0))

    ticks_per_step = ticks_per_beat // 4  # 16th-note grid

    # Tuple: (tick, sort_order, message) — process note_off (0) before note_on (1)
    events: List[Tuple[int, int, mido.Message]] = []
    for note in notes:
        start_tick = int(note.start_step) * ticks_per_step
        end_tick = start_tick + max(1, int(note.duration_steps)) * ticks_per_step
        ch = max(0, min(15, int(note.channel)))
        pitch = max(0, min(127, int(note.pitch)))
        vel = max(1, min(127, int(note.velocity)))

        events.append(
            (start_tick, 1, mido.Message("note_on", channel=ch, note=pitch, velocity=vel, time=0))
        )
        events.append(
            (end_tick, 0, mido.Message("note_off", channel=ch, note=pitch, velocity=0, time=0))
        )

    events.sort(key=lambda item: (item[0], item[1], item[2].channel, item[2].note))

    last_tick = 0
    for tick, _, msg in events:
        delta = max(0, tick - last_tick)
        msg.time = delta
        track.append(msg)
        last_tick = tick

    track.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(str(path))
    return path
