import argparse
import os
import subprocess
import time

try:
    import winsound
except ImportError:
    winsound = None

import cv2
import imageio_ffmpeg
import numpy as np

from ascii_utils import (
    build_bgr_glyph_bank,
    detect_vertical_crop,
    generate_intro_particles,
    load_mono_font,
    load_video_frames,
    resolve_video_path,
    validate_ascii_chars,
)

# --- Configuration ---
VIDEO_PATH = resolve_video_path()
WINDOW_NAME = "ASCII Eyes"
TEMP_AUDIO = "temp_live_audio.wav"

COLS = 115              # Width in characters (115 * 8 = 920 px)
CELL_W = 8
CELL_H = 12
FONT_SIZE = 12
INTRO_DURATION = 2.5    # Seconds for scatter-to-eyes animation
AUTO_CROP_BARS = True   # Removes top/bottom black bars to sharpen details
PLAY_AUDIO = True       # Plays audio natively on Windows via winsound

BG_COLOR = (5, 5, 5)        # Near-black background (BGR)
FG_COLOR = (240, 240, 240)  # Off-white ASCII characters (RGB)
ASCII_CHARS = " .:-=+*#%@"

# Floating window position (shifted right so VS Code stays visible on the left)
WIN_POS_X = 320
WIN_POS_Y = 90


def parse_args(argv=None):
    """Parses optional CLI arguments for live playback."""
    parser = argparse.ArgumentParser(description="Live floating ASCII eyes window.")
    parser.add_argument("--video", default=None, help="Input video path (defaults to eyes.mp4).")
    parser.add_argument("--no-audio", action="store_true", help="Mute audio playback.")
    return parser.parse_args(argv)


def extract_audio_wav(video_path, wav_path):
    """Extracts a temporary mono WAV file for playback with winsound."""
    try:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", video_path,
            "-vn", "-ac", "1", "-ar", "44100",
            "-c:a", "pcm_s16le",
            wav_path,
        ]
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return os.path.exists(wav_path)
    except Exception:
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass
        return False


def main():
    validate_ascii_chars(ASCII_CHARS)
    args = parse_args()
    video_path = resolve_video_path(args.video)
    play_audio = PLAY_AUDIO and (not args.no_audio)

    print("Loading and processing video frames...")
    crop_bounds = detect_vertical_crop(video_path) if AUTO_CROP_BARS else (0, 0)
    ascii_frames, rows, src_fps = load_video_frames(
        video_path, COLS, CELL_W, CELL_H, ASCII_CHARS, crop_bounds, AUTO_CROP_BARS
    )
    total_frames = len(ascii_frames)

    win_w = COLS * CELL_W
    win_h = rows * CELL_H

    # Cap window height so it fits comfortably on laptop displays
    disp_w, disp_h = win_w, win_h
    if disp_h > 620:
        scale = 620 / disp_h
        disp_w = int(win_w * scale)
        disp_h = 620

    font = load_mono_font(FONT_SIZE)
    glyph_bank = build_bgr_glyph_bank(ASCII_CHARS, font, CELL_W, CELL_H, BG_COLOR, FG_COLOR)
    particles = generate_intro_particles(
        ascii_frames[0], COLS, rows, CELL_W, CELL_H, win_w, win_h
    )

    audio_ready = play_audio and (winsound is not None) and extract_audio_wav(video_path, TEMP_AUDIO)

    print("Running live window... (Space: pause/resume, R: replay intro, ESC/Q: quit)")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, disp_w, disp_h)
    cv2.moveWindow(WINDOW_NAME, WIN_POS_X, WIN_POS_Y)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass

    if audio_ready:
        winsound.PlaySound(
            TEMP_AUDIO,
            winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP,
        )

    try:
        paused = False
        elapsed = 0.0
        last_tick = time.perf_counter()
        while True:
            t_frame_start = time.perf_counter()
            if not paused:
                elapsed += t_frame_start - last_tick
            last_tick = t_frame_start

            if elapsed < INTRO_DURATION:
                canvas = np.empty((win_h, win_w, 3), dtype=np.uint8)
                canvas[:] = BG_COLOR
                t = min(elapsed / INTRO_DURATION, 1.0)
                ease = 1.0 - (1.0 - t) ** 3

                for sx, sy, tx, ty, c_idx in particles:
                    x = int(sx + (tx - sx) * ease)
                    y = int(sy + (ty - sy) * ease)
                    x1 = max(0, x)
                    y1 = max(0, y)
                    x2 = min(win_w, x + CELL_W)
                    y2 = min(win_h, y + CELL_H)
                    if x1 < x2 and y1 < y2:
                        gx1 = x1 - x
                        gy1 = y1 - y
                        gx2 = gx1 + (x2 - x1)
                        gy2 = gy1 + (y2 - y1)
                        patch = glyph_bank[c_idx, gy1:gy2, gx1:gx2]
                        dest = canvas[y1:y2, x1:x2]
                        np.maximum(dest, patch, out=dest)
            else:
                frame_idx = int((elapsed - INTRO_DURATION) * src_fps) % total_frames
                grid = ascii_frames[frame_idx]
                canvas = glyph_bank[grid].transpose(0, 2, 1, 3, 4).reshape(win_h, win_w, 3)

            cv2.imshow(WINDOW_NAME, canvas)

            render_ms = (time.perf_counter() - t_frame_start) * 1000.0
            wait_ms = max(1, int((1000.0 / src_fps) - render_ms))
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                paused = not paused
            elif key in (ord("r"), ord("R")):
                elapsed = 0.0
                paused = False

            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        if audio_ready and winsound is not None:
            winsound.PlaySound(None, 0)
        if os.path.exists(TEMP_AUDIO):
            try:
                os.remove(TEMP_AUDIO)
            except OSError:
                pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
