"""Real-time polyphonic audio synthesis engine for Pixmel.

Uses numpy + sounddevice callback streaming with selectable waveforms,
a short click-free ADSR envelope, dynamic polyphony gain scaling,
and tanh soft clipping so dense pixel art stays clean and musical.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import sounddevice as sd  # type: ignore

    HAS_SOUNDDEVICE = True
except (ImportError, OSError):
    sd = None  # type: ignore
    HAS_SOUNDDEVICE = False

from image_to_midi import NoteEvent

WAVEFORM_SINE = "Sine"
WAVEFORM_TRIANGLE = "Triangle"
WAVEFORM_PLUCK = "Pluck/Bell"
WAVEFORMS: Tuple[str, ...] = (WAVEFORM_SINE, WAVEFORM_TRIANGLE, WAVEFORM_PLUCK)


def midi_to_freq(pitch: int) -> float:
    """Convert a MIDI note number to frequency in Hz (A4 = 440 Hz)."""
    return 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))


@dataclass
class _ActiveVoice:
    freq: float
    velocity: float
    phase: float
    samples_elapsed: int
    note_samples: int
    release_samples: int
    waveform: str
    done: bool = False


class AudioEngine:
    """Thread-safe polyphonic synthesizer with sample-accurate playhead tracking."""

    def __init__(self, sample_rate: int = 44100, blocksize: int = 512) -> None:
        self.sample_rate = int(sample_rate)
        self.blocksize = int(blocksize)

        self._lock = threading.Lock()
        self._stream: Optional[object] = None
        self._is_playing = False
        self._loop = True

        self._bpm = 140.0
        self._total_steps = 64
        self._waveform = WAVEFORM_PLUCK
        self._master_gain = 0.72

        self._notes_by_step: Dict[int, List[NoteEvent]] = {}
        self._voices: List[_ActiveVoice] = []
        self._sample_pos = 0
        self._last_triggered_step = -1

    @property
    def available(self) -> bool:
        """Return True if sounddevice audio output is available."""
        return HAS_SOUNDDEVICE

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._is_playing

    def set_sequence(
        self, notes: Sequence[NoteEvent], total_steps: int, bpm: float
    ) -> None:
        """Replace the scheduled note sequence safely while playing or stopped."""
        grouped: Dict[int, List[NoteEvent]] = {}
        for note in notes:
            grouped.setdefault(int(note.start_step), []).append(note)

        with self._lock:
            self._notes_by_step = grouped
            self._total_steps = max(1, int(total_steps))
            self._bpm = max(20.0, min(300.0, float(bpm)))

            # If pattern shrank while playing, wrap position cleanly.
            loop_samples = self._loop_samples_locked()
            if loop_samples > 0 and self._sample_pos >= loop_samples:
                self._sample_pos %= loop_samples
                self._last_triggered_step = -1

    def set_bpm(self, bpm: float) -> None:
        with self._lock:
            new_bpm = max(20.0, min(300.0, float(bpm)))
            if new_bpm == self._bpm:
                return
            current_step = self._current_step_locked()
            self._bpm = new_bpm
            self._sample_pos = int(current_step * self._samples_per_step_locked())

    def set_waveform(self, waveform: str) -> None:
        if waveform not in WAVEFORMS:
            waveform = WAVEFORM_PLUCK
        with self._lock:
            self._waveform = waveform

    def set_loop(self, enabled: bool) -> None:
        with self._lock:
            self._loop = bool(enabled)

    def get_current_step(self) -> float:
        """Return the current playhead position in fractional 16th-note steps."""
        with self._lock:
            return self._current_step_locked()

    def start(self) -> None:
        """Start real-time audio playback from step 0."""
        if not HAS_SOUNDDEVICE:
            raise RuntimeError(
                "sounddevice is not available. Install it with: pip install sounddevice"
            )

        self.stop()
        with self._lock:
            self._sample_pos = 0
            self._last_triggered_step = -1
            self._voices.clear()
            self._is_playing = True

        self._stream = sd.OutputStream(  # type: ignore[union-attr]
            samplerate=self.sample_rate,
            blocksize=self.blocksize,
            channels=1,
            dtype="float32",
            callback=self._audio_callback,
        )
        self._stream.start()  # type: ignore[attr-defined]

    def stop(self) -> None:
        """Stop playback and reset playhead."""
        stream = None
        with self._lock:
            self._is_playing = False
            self._voices.clear()
            self._sample_pos = 0
            self._last_triggered_step = -1
            stream = self._stream
            self._stream = None

        if stream is not None:
            try:
                stream.stop()  # type: ignore[attr-defined]
                stream.close()  # type: ignore[attr-defined]
            except Exception:
                pass

    def render_offline(self, frames: int) -> np.ndarray:
        """Render `frames` samples offline (useful for testing/verification)."""
        out = np.zeros(int(frames), dtype=np.float32)
        with self._lock:
            was_playing = self._is_playing
            self._is_playing = True
            self._render_block_locked(out)
            self._is_playing = was_playing
        return out

    def _samples_per_step_locked(self) -> float:
        seconds_per_beat = 60.0 / self._bpm
        seconds_per_step = seconds_per_beat / 4.0  # 16th-note steps
        return max(1.0, seconds_per_step * self.sample_rate)

    def _loop_samples_locked(self) -> int:
        return max(1, int(round(self._total_steps * self._samples_per_step_locked())))

    def _current_step_locked(self) -> float:
        sps = self._samples_per_step_locked()
        if sps <= 0:
            return 0.0
        return (self._sample_pos / sps) % self._total_steps

    def _audio_callback(
        self, outdata: np.ndarray, frames: int, _time_info: object, _status: object
    ) -> None:
        buffer = np.zeros(frames, dtype=np.float32)
        with self._lock:
            if self._is_playing:
                self._render_block_locked(buffer)
        outdata[:, 0] = buffer

    def _trigger_step_locked(self, step: int) -> None:
        events = self._notes_by_step.get(step)
        if not events:
            return

        sps = self._samples_per_step_locked()
        release_samples = max(64, int(0.025 * self.sample_rate))
        # Cap simultaneous voices gently to avoid runaway CPU on extreme images.
        max_voices = 96

        for note in events:
            if len(self._voices) >= max_voices:
                # Replace oldest active voice to keep playback responsive.
                self._voices.pop(0)
            note_samples = max(128, int(round(note.duration_steps * sps)))
            self._voices.append(
                _ActiveVoice(
                    freq=midi_to_freq(note.pitch),
                    velocity=max(0.05, min(1.0, note.velocity / 127.0)),
                    phase=0.0,
                    samples_elapsed=0,
                    note_samples=note_samples,
                    release_samples=release_samples,
                    waveform=self._waveform,
                )
            )

    def _render_block_locked(self, out: np.ndarray) -> None:
        frames = out.shape[0]
        sps = self._samples_per_step_locked()
        loop_samples = self._loop_samples_locked()

        # Trigger any steps crossed during this buffer.
        cursor = self._sample_pos
        end_pos = cursor + frames
        start_step = int(cursor / sps)
        end_step = int((end_pos - 1) / sps)

        for raw_step in range(start_step, end_step + 1):
            if not self._loop and raw_step >= self._total_steps:
                self._is_playing = False
                break
            wrapped_step = raw_step % self._total_steps
            if wrapped_step != self._last_triggered_step:
                self._trigger_step_locked(wrapped_step)
                self._last_triggered_step = wrapped_step

        if not self._voices:
            self._sample_pos = (self._sample_pos + frames) % loop_samples
            return

        mix = np.zeros(frames, dtype=np.float32)
        t_idx = np.arange(frames, dtype=np.float32)
        attack_samples = max(32, int(0.005 * self.sample_rate))
        two_pi = 2.0 * np.pi

        active_count = len(self._voices)
        # Dynamic gain scaling based on active polyphony so dense chords don't distort.
        poly_scale = 1.0 / np.sqrt(max(1.0, float(active_count)))

        remaining_voices: List[_ActiveVoice] = []
        for voice in self._voices:
            total_voice_samples = voice.note_samples + voice.release_samples
            samples_left = total_voice_samples - voice.samples_elapsed
            if samples_left <= 0:
                continue

            n = min(frames, samples_left)
            phase_inc = two_pi * voice.freq / self.sample_rate
            phases = voice.phase + phase_inc * t_idx[:n]
            voice.phase = float((voice.phase + phase_inc * n) % two_pi)

            # Waveform generation
            if voice.waveform == WAVEFORM_SINE:
                wave = np.sin(phases)
            elif voice.waveform == WAVEFORM_TRIANGLE:
                norm = (phases / two_pi) % 1.0
                wave = 4.0 * np.abs(norm - 0.5) - 1.0
            else:
                # Pluck/Bell: warm fundamental + damped 2nd & 3rd harmonics
                age_sec = (voice.samples_elapsed + t_idx[:n]) / float(self.sample_rate)
                decay_h2 = np.exp(-age_sec * 8.0)
                decay_h3 = np.exp(-age_sec * 14.0)
                wave = (
                    0.72 * np.sin(phases)
                    + 0.20 * decay_h2 * np.sin(2.0 * phases)
                    + 0.08 * decay_h3 * np.sin(3.0 * phases)
                )

            # Short ADSR-style envelope (attack + gentle decay + smooth release)
            pos = voice.samples_elapsed + t_idx[:n]
            env = np.ones(n, dtype=np.float32)

            # Attack ramp
            attack_mask = pos < attack_samples
            if np.any(attack_mask):
                env[attack_mask] = pos[attack_mask] / float(attack_samples)

            # Pluck natural decay inside sustain segment
            if voice.waveform == WAVEFORM_PLUCK:
                age_sec = pos / float(self.sample_rate)
                env *= np.exp(-age_sec * 3.8).astype(np.float32)

            # Release ramp after note_samples
            release_mask = pos >= voice.note_samples
            if np.any(release_mask):
                rel_progress = (pos[release_mask] - voice.note_samples) / float(
                    max(1, voice.release_samples)
                )
                env[release_mask] *= np.clip(1.0 - rel_progress, 0.0, 1.0)

            mix[:n] += (wave * env * voice.velocity).astype(np.float32)
            voice.samples_elapsed += n

            if voice.samples_elapsed < total_voice_samples:
                remaining_voices.append(voice)

        self._voices = remaining_voices

        # Polyphony gain scaling + soft clipping via tanh
        scaled = mix * poly_scale * 1.15
        out[:] = (np.tanh(scaled) * self._master_gain).astype(np.float32)

        if self._loop:
            self._sample_pos = (self._sample_pos + frames) % loop_samples
        else:
            self._sample_pos += frames
            if self._sample_pos >= loop_samples:
                self._sample_pos = 0
                self._is_playing = False
