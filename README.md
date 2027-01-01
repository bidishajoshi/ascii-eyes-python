# ASCII Eyes Animation (Python)

Convert any video into a scatter-to-eyes ASCII art animation (` .:-=+*#%@`) — no `pygame` required. Works smoothly on Python 3.12–3.14.

Includes two modes:
- **`live_ascii_window.py`** — Opens an always-on-top floating ASCII popup window over VS Code (great for recording coding Reels) with scatter intro + live audio playback on Windows (`winsound`).
- **`make_ascii_video.py`** — Renders a 1080×1920 vertical H.264 MP4 (`ascii_eyes_final.mp4`) directly with original audio merged via `imageio-ffmpeg`.

## Requirements

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install opencv-python numpy pillow imageio-ffmpeg
```

> **Windows tip:** If `python` opens the Microsoft Store shortcut, replace `python` / `pip` with `py` / `py -m pip`.

## Setup

1. Put your own input video in the same folder as the scripts and name it **`eyes.mp4`** (or `video_1.mp4`, or pass `--video path/to/video.mp4`).
   - Or generate **`eyes.png`** and an animated **`eyes.mp4`** directly from a portrait photo (auto-detects frontal faces or accepts explicit eye coordinates):
     ```bash
     py photo_to_eyes.py path/to/photo.jpg --left-eye 316.5 385.0 --right-eye 348.5 368.0
     ```
     Pass `--no-blink` to disable blinking or `--scale` to adjust zoom.
2. Run either script from that folder.

## Modules & Tests

- **`ascii_utils.py`** — Shared font loader, glyph bank builder, intro particle generator, vertical black-bar detection, ASCII text/grid converters, and contrast-normalized frame loader.
- **`photo_to_eyes.py`** — Crops, levels, enhances, and animates natural blinking + subtle breathing motion from a still portrait photo into `eyes.png` and `eyes.mp4`.
- **`export_ascii_art.py`** — Exports an ASCII text file (`.txt`) or rendered `.png` snapshot from an image or video frame.

Run the unit tests:
```bash
py -m unittest discover -s tests -v
```

## Usage

### 1. Live Floating Window (over VS Code)
```bash
py live_ascii_window.py
```
- Press **`Space`** to pause/resume, **`R`** to replay the scatter intro, and **`ESC`** or **`Q`** to close.
- Pass `--no-audio` (or set `PLAY_AUDIO = False`) to mute audio, or `--video path/to/clip.mp4`.
- Adjust `WIN_POS_X`, `WIN_POS_Y`, or `COLS` to position the window next to your code.
- *(Note: Live audio uses `winsound` on Windows; on macOS/Linux the visual animation runs silently.)*

### 2. Export Full HD 9:16 MP4 with Audio
```bash
py make_ascii_video.py
```
- Outputs **`ascii_eyes_final.mp4`** in the same folder.
- Optional flags: `--video`, `--output`, `--cols`, `--intro-duration`, `--no-crop`, `--quiet`, `--preset`, `--gamma`, `--fps`.

### 3. Export ASCII Text / PNG / HTML Snapshot
```bash
py export_ascii_art.py eyes.png --txt eyes_ascii.txt --png eyes_ascii.png --html eyes_ascii.html --theme emerald
```
- Batch export video frames: `py export_ascii_art.py eyes.mp4 --batch-frames 0 60 120` (or `--time 3.3` for a timestamp).
- All CLI tools support `--theme` (`mono`, `emerald`, `amber`, `ice`, `matrix`, `rose`), `--ramp` (`classic`, `dense`, `blocks`, `minimal`), `--gamma`, and `--invert`.

## Presets

- **Character ramps (`presets.py`):** `classic`, `dense`, `blocks`, `minimal`
- **Color themes (`presets.py`):** `mono`, `emerald`, `amber`, `ice`, `matrix`, `rose`
- **Canvas presets (`presets.py`):** `reels` (1080×1920), `square` (1080×1080), `landscape` (1920×1080), `portrait_hd` (720×1280), `wide_4k` (3840×2160)

## Customization

- **Characters:** Edit `ASCII_CHARS = " .:-=+*#%@"`
- **Detail/Width:** Change `COLS` (higher = sharper detail, slower rendering)
- **Intro animation length:** Change `INTRO_DURATION` (in seconds)
- **Black bar auto-crop:** Toggle `AUTO_CROP_BARS`

Made by **Adarsh Raj** (`@houseofadarsh_`)
