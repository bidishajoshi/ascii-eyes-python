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
    ease_out_cubic,
    generate_intro_particles,
    load_mono_font,
    load_video_frames,
    render_ascii_bgr_frame,
    render_particles_frame,
    resolve_video_path,
    validate_ascii_chars,
)
from presets import get_char_ramp, get_color_theme, list_presets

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
    parser.add_argument("--theme", default="mono", help="Color theme (mono, emerald, amber, ice).")
    parser.add_argument("--ramp", default="classic", help="ASCII character ramp preset.")
    parser.add_argument("--invert", action="store_true", help="Invert brightness mapping.")
    parser.add_argument("--cols", type=int, default=COLS, help="Width in ASCII characters.")
    parser.add_argument("--fps-limit", type=float, default=0.0, help="Optional max display FPS cap.")
    parser.add_argument("--gamma", type=float, default=1.0, help="Contrast gamma adjustment (>0).")
    parser.add_argument("--list-presets", action="store_true", help="Print available presets and exit.")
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
    args = parse_args()
    if args.list_presets:
        for kind, names in list_presets().items():
            print(f"{kind}: {', '.join(names)}")
        return
    ascii_chars = validate_ascii_chars(get_char_ramp(args.ramp))
    bg_color, fg_color = get_color_theme(args.theme)
    video_path = resolve_video_path(args.video)
    play_audio = PLAY_AUDIO and (not args.no_audio)

    print("Loading and processing video frames...")
    crop_bounds = detect_vertical_crop(video_path) if AUTO_CROP_BARS else (0, 0)
    cols = max(1, args.cols)
    ascii_frames, rows, src_fps = load_video_frames(
        video_path, cols, CELL_W, CELL_H, ascii_chars, crop_bounds, AUTO_CROP_BARS, invert=args.invert, gamma=args.gamma
    )
    total_frames = len(ascii_frames)
    target_fps = min(src_fps, args.fps_limit) if args.fps_limit > 0 else src_fps

    win_w = cols * CELL_W
    win_h = rows * CELL_H

    # Cap window height so it fits comfortably on laptop displays
    disp_w, disp_h = win_w, win_h
    if disp_h > 620:
        scale = 620 / disp_h
        disp_w = int(win_w * scale)
        disp_h = 620

    font = load_mono_font(FONT_SIZE)
    glyph_bank = build_bgr_glyph_bank(ascii_chars, font, CELL_W, CELL_H, bg_color, fg_color)
    particles = generate_intro_particles(
        ascii_frames[0], cols, rows, CELL_W, CELL_H, win_w, win_h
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
                ease = ease_out_cubic(elapsed / INTRO_DURATION)
                canvas = render_particles_frame(
                    particles, glyph_bank, win_w, win_h, CELL_W, CELL_H, ease, bg_color
                )
            else:
                frame_idx = int((elapsed - INTRO_DURATION) * src_fps) % total_frames
                canvas = render_ascii_bgr_frame(ascii_frames[frame_idx], glyph_bank, CELL_W, CELL_H)

            cv2.imshow(WINDOW_NAME, canvas)

            render_ms = (time.perf_counter() - t_frame_start) * 1000.0
            wait_ms = max(1, int((1000.0 / target_fps) - render_ms))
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
