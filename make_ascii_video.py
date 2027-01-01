import argparse
import os
import subprocess
import sys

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
from presets import get_canvas_preset, get_char_ramp, get_color_theme

# --- Configuration ---
VIDEO_PATH = resolve_video_path()
TEMP_VIDEO = "temp_ascii_silent.mp4"   # Temporary file (auto-removed)
OUTPUT_PATH = "ascii_eyes_final.mp4"   # Final H.264 MP4 output with audio

COLS = 135              # 135 * 8 = 1080 px (Full HD width)
CELL_W = 8
CELL_H = 12
FONT_SIZE = 12
OUT_W = 1080
OUT_H = 1920            # 9:16 vertical format for Reels/Shorts
INTRO_DURATION = 2.5    # Seconds for scatter-to-eyes intro
AUTO_CROP_BARS = True   # Removes top/bottom black bars to sharpen details

BG_COLOR = (5, 5, 5)
FG_COLOR = (240, 240, 240)
# Dark-to-bright ASCII characters
ASCII_CHARS = " .:-=+*#%@"


def parse_args(argv=None):
    """Parses optional CLI arguments for offline MP4 rendering."""
    parser = argparse.ArgumentParser(description="Render 9:16 ASCII eyes MP4 video.")
    parser.add_argument("--video", default=None, help="Input video path (defaults to eyes.mp4).")
    parser.add_argument("--output", default=OUTPUT_PATH, help="Final H.264 MP4 output path.")
    parser.add_argument("--cols", type=int, default=COLS, help="Grid width in characters.")
    parser.add_argument("--intro-duration", type=float, default=INTRO_DURATION, help="Scatter intro seconds.")
    parser.add_argument("--no-crop", action="store_true", help="Disable automatic black-bar cropping.")
    parser.add_argument("--quiet", action="store_true", help="Reduce console progress logging.")
    parser.add_argument("--theme", default="mono", help="Color theme (mono, emerald, amber, ice).")
    parser.add_argument("--ramp", default="classic", help="ASCII character ramp preset.")
    parser.add_argument("--preset", default="reels", help="Canvas preset (reels, square, landscape).")
    parser.add_argument("--invert", action="store_true", help="Invert brightness mapping.")
    parser.add_argument("--gamma", type=float, default=1.0, help="Contrast gamma adjustment (>0).")
    parser.add_argument("--fps", type=float, default=0.0, help="Override output FPS (0 keeps source FPS).")
    return parser.parse_args(argv)


def render_video(
    video_path,
    output_path,
    cols=COLS,
    intro_duration=INTRO_DURATION,
    auto_crop=AUTO_CROP_BARS,
    quiet=False,
    theme="mono",
    ramp="classic",
    preset="reels",
    invert=False,
    gamma=1.0,
    fps_override=0.0,
):
    """Renders scatter-to-eyes ASCII animation to an H.264 MP4 with optional audio."""
    ascii_chars = validate_ascii_chars(get_char_ramp(ramp))
    bg_color, fg_color = get_color_theme(theme)
    out_w, out_h = get_canvas_preset(preset)
    if not quiet:
        print("1/3 Analyzing video and loading frames...")
    crop_bounds = detect_vertical_crop(video_path) if auto_crop else (0, 0)
    ascii_frames, rows, src_fps = load_video_frames(
        video_path, cols, CELL_W, CELL_H, ascii_chars, crop_bounds, auto_crop, invert=invert, gamma=gamma
    )
    out_fps = fps_override if fps_override > 0 else src_fps

    ascii_w = cols * CELL_W
    ascii_h = rows * CELL_H

    # Even dimensions required for libx264 (yuv420p)
    canvas_w = max(out_w, ascii_w)
    canvas_h = max(out_h, ascii_h)
    canvas_w += canvas_w % 2
    canvas_h += canvas_h % 2

    offset_x = (canvas_w - ascii_w) // 2
    offset_y = (canvas_h - ascii_h) // 2

    font = load_mono_font(FONT_SIZE)
    glyph_bank = build_bgr_glyph_bank(ascii_chars, font, CELL_W, CELL_H, bg_color, fg_color)
    particles = generate_intro_particles(
        ascii_frames[0], cols, rows, CELL_W, CELL_H, canvas_w, canvas_h, offset_x, offset_y
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(TEMP_VIDEO, fourcc, out_fps, (canvas_w, canvas_h))
    if not writer.isOpened():
        print("Error: Could not create temporary video file.")
        sys.exit(1)

    intro_frames = int(intro_duration * out_fps)
    total_frames = len(ascii_frames)
    if not quiet:
        print(f"2/3 Rendering frames ({total_frames} frames @ {out_fps:.2f} FPS)...")

    try:
        for frame_idx, grid in enumerate(ascii_frames):
            if frame_idx < intro_frames:
                ease = ease_out_cubic(frame_idx / max(1, intro_frames))
                canvas = render_particles_frame(
                    particles, glyph_bank, canvas_w, canvas_h, CELL_W, CELL_H, ease, bg_color
                )
            else:
                canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
                canvas[:] = bg_color
                ascii_bgr = render_ascii_bgr_frame(grid, glyph_bank, CELL_W, CELL_H)
                canvas[offset_y : offset_y + ascii_h, offset_x : offset_x + ascii_w] = ascii_bgr

            writer.write(canvas)

            if not quiet and ((frame_idx + 1) % 60 == 0 or frame_idx + 1 == total_frames):
                print(f"    Progress: {frame_idx + 1}/{total_frames}")

        writer.release()

        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        if not quiet:
            print("3/3 Merging original audio and encoding H.264 MP4...")
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", TEMP_VIDEO,
            "-i", video_path,
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-shortest",
            output_path,
        ]
        subprocess.run(cmd, check=True)
        print(f"\nDone! Final video saved as: {output_path}")
    finally:
        writer.release()
        if os.path.exists(TEMP_VIDEO):
            try:
                os.remove(TEMP_VIDEO)
            except OSError:
                pass


def main():
    args = parse_args()
    render_video(
        resolve_video_path(args.video),
        args.output,
        cols=args.cols,
        intro_duration=args.intro_duration,
        auto_crop=not args.no_crop,
        quiet=args.quiet,
        theme=args.theme,
        ramp=args.ramp,
        preset=args.preset,
        invert=args.invert,
        gamma=args.gamma,
        fps_override=args.fps,
    )


if __name__ == "__main__":
    main()
