import os
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def validate_ascii_chars(ascii_chars):
    """Validates that the ASCII character ramp has at least two characters."""
    if not isinstance(ascii_chars, str) or len(ascii_chars) < 2:
        raise ValueError("ASCII_CHARS must be a string with at least 2 characters.")
    return ascii_chars


def compute_grid_rows(img_height, img_width, cols, cell_w, cell_h):
    """Computes aspect-ratio-corrected ASCII row count for an image frame."""
    if img_height <= 0 or img_width <= 0:
        raise ValueError("Image dimensions must be positive.")
    return max(1, int((img_height / img_width) * cols * (cell_w / cell_h)))


def normalize_contrast(values, lo, hi, invert=False, gamma=1.0):
    """Normalizes numeric array values to [0.0, 1.0] with gamma and optional inversion."""
    if gamma <= 0:
        raise ValueError("gamma must be positive.")
    if hi - lo < 1e-5:
        hi = lo + 1.0
    normalized = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    if gamma != 1.0:
        normalized = np.power(normalized, gamma)
    return 1.0 - normalized if invert else normalized


def validate_percentiles(low_pct, high_pct):
    """Ensures percentile contrast bounds satisfy 0 <= low_pct < high_pct <= 100."""
    if not (0.0 <= low_pct < high_pct <= 100.0):
        raise ValueError("Percentiles must satisfy 0 <= low_pct < high_pct <= 100.")


def image_to_ascii_grid(gray, cols, cell_w, cell_h, ascii_chars, invert=False, low_pct=5.0, high_pct=95.0, gamma=1.0):
    """Maps a single grayscale image to an ASCII character index grid."""
    validate_ascii_chars(ascii_chars)
    validate_percentiles(low_pct, high_pct)
    if gray is None or gray.size == 0:
        raise ValueError("Input grayscale image cannot be empty.")
    if cols < 1 or cell_w < 1 or cell_h < 1:
        raise ValueError("cols, cell_w, and cell_h must be >= 1.")
    h, w = gray.shape[:2]
    rows = compute_grid_rows(h, w, cols, cell_w, cell_h)
    small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(small, low_pct), np.percentile(small, high_pct)
    normalized = normalize_contrast(small, lo, hi, invert=invert, gamma=gamma)
    return (normalized * (len(ascii_chars) - 1)).astype(np.int32)


def render_ascii_text(grid, ascii_chars):
    """Converts a 2D index grid into a newline-separated ASCII string."""
    validate_ascii_chars(ascii_chars)
    return "\n".join("".join(ascii_chars[int(idx)] for idx in row) for row in grid)


def resolve_video_path(preferred=None):
    """Returns preferred video path if provided, else eyes.mp4 or video_1.mp4."""
    if preferred:
        return preferred
    return "eyes.mp4" if os.path.exists("eyes.mp4") else "video_1.mp4"


def load_mono_font(size):
    """Loads the first available monospace font, falling back to PIL default."""
    candidates = [
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\courbd.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def build_bgr_glyph_bank(ascii_chars, font, cell_w, cell_h, bg_color=(5, 5, 5), fg_color=(240, 240, 240)):
    """Pre-renders each ASCII character as a BGR pixel tile array."""
    bank = []
    bg_rgb = (bg_color[2], bg_color[1], bg_color[0])
    for ch in ascii_chars:
        tile = Image.new("RGB", (cell_w, cell_h), bg_rgb)
        ImageDraw.Draw(tile).text((0, 0), ch, font=font, fill=fg_color)
        arr_bgr = cv2.cvtColor(np.array(tile, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        bank.append(arr_bgr)
    return np.stack(bank, axis=0)


def generate_intro_particles(
    first_frame,
    cols,
    rows,
    cell_w,
    cell_h,
    canvas_w,
    canvas_h,
    offset_x=0,
    offset_y=0,
    seed=None,
):
    """Generates scatter-to-eyes particle coordinates for non-empty cells."""
    rng = random.Random(seed) if seed is not None else random
    particles = []
    for r in range(rows):
        for c in range(cols):
            c_idx = int(first_frame[r, c])
            if c_idx == 0:
                continue
            tx = offset_x + c * cell_w
            ty = offset_y + r * cell_h
            sx = rng.randint(-50, canvas_w + 50)
            sy = rng.randint(-50, canvas_h + 50)
            particles.append((sx, sy, tx, ty, c_idx))
    return particles


def ease_out_cubic(progress):
    """Computes cubic ease-out factor for normalized progress in [0.0, 1.0]."""
    t = min(max(float(progress), 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


def render_particles_frame(particles, glyph_bank, canvas_w, canvas_h, cell_w, cell_h, ease, bg_color=(5, 5, 5)):
    """Renders a scatter-to-eyes intro frame onto a fresh BGR canvas."""
    canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = bg_color
    for sx, sy, tx, ty, c_idx in particles:
        x = int(sx + (tx - sx) * ease)
        y = int(sy + (ty - sy) * ease)
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(canvas_w, x + cell_w)
        y2 = min(canvas_h, y + cell_h)
        if x1 < x2 and y1 < y2:
            gx1 = x1 - x
            gy1 = y1 - y
            patch = glyph_bank[c_idx, gy1 : gy1 + (y2 - y1), gx1 : gx1 + (x2 - x1)]
            dest = canvas[y1:y2, x1:x2]
            np.maximum(dest, patch, out=dest)
    return canvas


def render_ascii_bgr_frame(grid, glyph_bank, cell_w, cell_h):
    """Vectorized conversion from an ASCII index grid to a BGR pixel image."""
    rows, cols = grid.shape
    return glyph_bank[grid].transpose(0, 2, 1, 3, 4).reshape(rows * cell_h, cols * cell_w, 3)


def detect_vertical_crop(path):
    """Detects top and bottom black bars and returns active row bounds."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{path}'. Put your video in this folder as 'eyes.mp4'.")
        sys.exit(1)

    row_max = None
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % 15 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            row_mean = gray.mean(axis=1)
            row_max = row_mean if row_max is None else np.maximum(row_max, row_mean)
        idx += 1
    cap.release()

    if row_max is None:
        print("Error: No frames found in video.")
        sys.exit(1)

    active = np.where(row_max > 15)[0]
    if len(active) < 50:
        return 0, len(row_max)
    return int(active[0]), int(active[-1]) + 1


def load_video_frames(
    path,
    cols,
    cell_w,
    cell_h,
    ascii_chars,
    crop_bounds,
    auto_crop_bars=True,
    invert=False,
    low_pct=5.0,
    high_pct=95.0,
    gamma=1.0,
):
    """Loads video frames and maps grayscale intensity to ASCII character indices."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{path}'. Put your video in this folder as 'eyes.mp4'.")
        sys.exit(1)

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0:
        src_fps = 30.0

    y1, y2 = crop_bounds
    raw_frames = []
    rows = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if auto_crop_bars:
            gray = gray[y1:y2, :]

        if rows is None:
            h, w = gray.shape
            rows = compute_grid_rows(h, w, cols, cell_w, cell_h)

        small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        raw_frames.append(small.astype(np.float32))

    cap.release()

    if not raw_frames:
        print("Error: No valid frames found in video.")
        sys.exit(1)

    validate_percentiles(low_pct, high_pct)
    # Fixed global contrast across the whole video to avoid flickering
    stack = np.stack(raw_frames, axis=0)
    lo, hi = np.percentile(stack, low_pct), np.percentile(stack, high_pct)
    num_chars = len(ascii_chars) - 1
    ascii_frames = [
        (normalize_contrast(frame, lo, hi, invert=invert, gamma=gamma) * num_chars).astype(np.int32)
        for frame in raw_frames
    ]

    return ascii_frames, rows, src_fps
