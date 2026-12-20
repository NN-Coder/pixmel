# Pixmel

**Pixmel** is a Python desktop application that transforms images (`PNG`, `JPG`, `WEBP`) into playable Piano Roll pixel art, complete with real-time in-app audio synthesis and standard multi-channel `.mid` export compatible with FL Studio.

## Features

- **Image-to-MIDI Pipeline:**
  - Resizes any image to a configurable grid (default `64 × 48`).
  - Maps the X-axis to 16th-note time steps and flips the Y-axis so lower rows are lower pitches and higher rows are higher pitches.
  - Alpha and luminance thresholding with optional **Brightness → Velocity** mapping.
  - Perceptual **FL Studio 16-color channel mapping** (MIDI channels `0–15` → FL Studio colors `1–16`), with a toggle for single-channel output.
- **Musicality Filters:**
  - **Edge Detection Mode:** Uses a built-in **NumPy Sobel** operator by default, or **OpenCV Canny** as an optional advanced option in **Settings**.
  - **Scale Quantization:** Snap rows to `Chromatic`, `Major`, `Minor`, `Minor Pentatonic`, or `Major Pentatonic` with any root note (`C`–`B`).
  - **Horizontal Run Merging:** Merge contiguous same-row, same-channel pixels into sustained notes.
- **Live Audio Playback:**
  - Polyphonic `numpy` + `sounddevice` synthesizer with selectable **Sine**, **Triangle**, and **Pluck/Bell** waveforms.
  - Short ADSR envelope, dynamic polyphony gain scaling, and `tanh` soft clipping to prevent distortion on dense pixel art.
  - Sample-accurate moving playhead synced directly to the audio callback.

## Setup

Requires **Python 3.9+**.

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Optional: OpenCV Edge Detection

The default edge detection engine (**NumPy Sobel**) requires no extra dependencies. To enable the advanced **OpenCV Canny** option in **Settings**:

```bash
pip install opencv-python
```

## Run

Using the included launcher script (automatically uses `.venv`):

```bash
./run.sh
```

Or run directly:

```bash
.venv/bin/python main.py
```

### One-Word Launch Alias (`pixmel`)

To launch Pixmel with a single word from any directory, add an alias to your shell config (e.g., `~/.zshrc` on macOS):

```bash
echo 'alias pixmel="/path/to/pixmel/run.sh"' >> ~/.zshrc
source ~/.zshrc
```

Then run it from anywhere with:

```bash
pixmel
```

## Using Exported `.mid` Files in FL Studio

1. Click **Export .mid** in Pixmel.
2. In FL Studio, drag the `.mid` file into a Channel Rack instrument or use **File → Import → MIDI file...** inside the Piano Roll.
3. Make sure **Import MIDI channel numbers** / color group import is preserved so each of the 16 note colors maps to MIDI channels `1–16`.

## License

Copyright (c) 2026 Pixmel. All rights reserved. See [LICENSE](LICENSE) for details.
