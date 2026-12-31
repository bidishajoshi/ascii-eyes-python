import argparse
import os

import cv2

from ascii_utils import (
    build_bgr_glyph_bank,
    image_to_ascii_grid,
    load_mono_font,
    render_ascii_text,
)
from presets import get_char_ramp, get_color_theme

DEFAULT_CHARS = " .:-=+*#%@"


def read_grayscale_source(path, frame_idx=0):
    """Reads a grayscale frame from an image file or a specific video frame."""
    ext = os.path.splitext(path)[1].lower()
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return gray

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read frame {frame_idx} from {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def export_snapshot(
    source_path,
    txt_out=None,
    png_out=None,
    cols=115,
    cell_w=8,
    cell_h=12,
    font_size=12,
    ascii_chars=DEFAULT_CHARS,
    frame_idx=0,
    theme="mono",
    invert=False,
):
    """Exports an ASCII text file and/or PNG image snapshot from an image or video frame."""
    gray = read_grayscale_source(source_path, frame_idx=frame_idx)
    grid = image_to_ascii_grid(gray, cols, cell_w, cell_h, ascii_chars, invert=invert)
    bg_color, fg_color = get_color_theme(theme)

    if txt_out:
        with open(txt_out, "w", encoding="utf-8") as handle:
            handle.write(render_ascii_text(grid, ascii_chars) + "\n")

    if png_out:
        rows = grid.shape[0]
        font = load_mono_font(font_size)
        bank = build_bgr_glyph_bank(ascii_chars, font, cell_w, cell_h, bg_color, fg_color)
        rendered = bank[grid].transpose(0, 2, 1, 3, 4).reshape(rows * cell_h, cols * cell_w, 3)
        cv2.imwrite(png_out, rendered)

    return grid


def parse_args(argv=None):
    """Parses CLI options for ASCII snapshot export."""
    parser = argparse.ArgumentParser(description="Export ASCII art text and PNG snapshot from an image or video.")
    parser.add_argument("source", nargs="?", default="eyes.png", help="Image or video path (default: eyes.png)")
    parser.add_argument("--frame", type=int, default=0, help="Frame index when source is a video.")
    parser.add_argument("--cols", type=int, default=115, help="Output width in characters.")
    parser.add_argument("--txt", default="eyes_ascii.txt", help="Output text file path (pass '' to skip).")
    parser.add_argument("--png", default="", help="Optional output PNG file path.")
    parser.add_argument("--theme", default="mono", help="Color theme (mono, emerald, amber, ice).")
    parser.add_argument("--ramp", default="classic", help="ASCII character ramp preset.")
    parser.add_argument("--invert", action="store_true", help="Invert brightness mapping.")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    export_snapshot(
        args.source,
        txt_out=args.txt or None,
        png_out=args.png or None,
        cols=args.cols,
        ascii_chars=get_char_ramp(args.ramp),
        frame_idx=args.frame,
        theme=args.theme,
        invert=args.invert,
    )
    print("Export complete.")


if __name__ == "__main__":
    main()
