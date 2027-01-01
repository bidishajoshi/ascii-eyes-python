import argparse
import html
import os

import cv2

from ascii_utils import (
    build_bgr_glyph_bank,
    image_to_ascii_grid,
    load_mono_font,
    render_ascii_bgr_frame,
    render_ascii_text,
)
from presets import get_char_ramp, get_color_theme

DEFAULT_CHARS = " .:-=+*#%@"


def read_grayscale_source(path, frame_idx=0, time_sec=None):
    """Reads a grayscale frame from an image file or video at frame_idx/time_sec."""
    ext = os.path.splitext(path)[1].lower()
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return gray

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    target_idx = frame_idx
    if time_sec is not None:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        target_idx = max(0, int(round(time_sec * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_idx))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read frame {target_idx} from {path}")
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
    html_out=None,
    gamma=1.0,
    time_sec=None,
):
    """Exports an ASCII text file and/or PNG image snapshot from an image or video frame."""
    gray = read_grayscale_source(source_path, frame_idx=frame_idx, time_sec=time_sec)
    grid = image_to_ascii_grid(gray, cols, cell_w, cell_h, ascii_chars, invert=invert, gamma=gamma)
    bg_color, fg_color = get_color_theme(theme)

    for out_path in (txt_out, png_out, html_out):
        if out_path:
            parent = os.path.dirname(os.path.abspath(out_path))
            if parent:
                os.makedirs(parent, exist_ok=True)

    if txt_out:
        with open(txt_out, "w", encoding="utf-8") as handle:
            handle.write(render_ascii_text(grid, ascii_chars) + "\n")

    if png_out:
        font = load_mono_font(font_size)
        bank = build_bgr_glyph_bank(ascii_chars, font, cell_w, cell_h, bg_color, fg_color)
        rendered = render_ascii_bgr_frame(grid, bank, cell_w, cell_h)
        cv2.imwrite(png_out, rendered)

    if html_out:
        bg_hex = f"#{bg_color[2]:02x}{bg_color[1]:02x}{bg_color[0]:02x}"
        fg_hex = f"#{fg_color[0]:02x}{fg_color[1]:02x}{fg_color[2]:02x}"
        escaped = html.escape(render_ascii_text(grid, ascii_chars))
        doc = (
            "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>ASCII Eyes</title></head>"
            f"<body style=\"margin:0;padding:24px;background:{bg_hex};color:{fg_hex};"
            "display:flex;justify-content:center;align-items:center;min-height:100vh;\">"
            f"<pre style=\"font:bold 11px/11px Consolas,monospace;margin:0;\">{escaped}</pre>"
            "</body></html>"
        )
        with open(html_out, "w", encoding="utf-8") as handle:
            handle.write(doc)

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
    parser.add_argument("--html", default="", help="Optional standalone HTML output path.")
    parser.add_argument("--gamma", type=float, default=1.0, help="Contrast gamma adjustment (>0).")
    parser.add_argument("--time", type=float, default=None, help="Timestamp in seconds for video source.")
    parser.add_argument("--batch-frames", type=int, nargs="+", default=None, help="Export multiple video frame indices.")
    return parser.parse_args(argv)


def export_batch_frames(
    source_path,
    frame_indices,
    out_dir,
    cols=115,
    ramp="classic",
    theme="mono",
    invert=False,
    gamma=1.0,
):
    """Exports TXT and PNG snapshots for a list of frame indices into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    chars = get_char_ramp(ramp)
    for idx in frame_indices:
        export_snapshot(
            source_path,
            txt_out=os.path.join(out_dir, f"frame_{idx:04d}.txt"),
            png_out=os.path.join(out_dir, f"frame_{idx:04d}.png"),
            cols=cols,
            ascii_chars=chars,
            frame_idx=idx,
            theme=theme,
            invert=invert,
            gamma=gamma,
        )


def main():
    args = parse_args()
    if args.batch_frames:
        export_batch_frames(
            args.source,
            args.batch_frames,
            out_dir="snapshots",
            cols=args.cols,
            ramp=args.ramp,
            theme=args.theme,
            invert=args.invert,
            gamma=args.gamma,
        )
    else:
        export_snapshot(
            args.source,
            txt_out=args.txt or None,
            png_out=args.png or None,
            cols=args.cols,
            ascii_chars=get_char_ramp(args.ramp),
            frame_idx=args.frame,
            theme=args.theme,
            invert=args.invert,
            html_out=args.html or None,
            gamma=args.gamma,
            time_sec=args.time,
        )
    print("Export complete.")


if __name__ == "__main__":
    main()
