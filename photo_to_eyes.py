import argparse
import os
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np

DEFAULT_EYES_CFG = [
    (218.0, 128.0, 232.0, 44.0, 20.0, 8.0),
    (672.0, 114.0, 234.0, 42.0, 20.0, -6.0),
]


def build_edge_vignette(out_w, out_h, strength=1.3):
    """Creates a smooth rectangular edge fade so background edges blend into black."""
    if strength <= 0:
        return np.ones((out_h, out_w, 1), dtype=np.float32)
    y_grid, x_grid = np.ogrid[:out_h, :out_w]
    top_fade = np.clip(y_grid / (out_h * 0.13), 0.0, 1.0)
    bot_fade = np.clip((out_h - 1 - y_grid) / (out_h * 0.13), 0.0, 1.0)
    left_fade = np.clip(x_grid / (out_w * 0.14), 0.0, 1.0)
    right_fade = np.clip((out_w - 1 - x_grid) / (out_w * 0.14), 0.0, 1.0)
    vig = (top_fade * bot_fade * left_fade * right_fade) ** strength
    return vig[:, :, None].astype(np.float32)


def extract_straight_eyes(
    img,
    left_eye,
    right_eye,
    out_w=900,
    out_h=390,
    scale=12.6,
    vignette_strength=1.3,
    contrast=1.9,
    sharpness=0.55,
    blink_times=(3.25, 6.10),
):
    """Levels, crops, denoises, and enhances the eye region from a portrait image."""
    p1 = np.array(left_eye, dtype=np.float64)
    p2 = np.array(right_eye, dtype=np.float64)
    center = tuple(((p1 + p2) / 2.0).tolist())
    dx, dy = p2 - p1
    angle = np.degrees(np.arctan2(dy, dx))

    mat = cv2.getRotationMatrix2D(center, angle, scale)
    mat[0, 2] += (out_w * 0.50) - center[0]
    mat[1, 2] += (out_h * 0.56) - center[1]

    straight = cv2.warpAffine(
        img, mat, (out_w, out_h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101
    )
    clean = cv2.bilateralFilter(straight, d=7, sigmaColor=20, sigmaSpace=20)
    blur = cv2.GaussianBlur(clean, (0, 0), 2.5)
    sharp = cv2.addWeighted(clean, 1.0 + sharpness, blur, -sharpness, 0)

    lab = cv2.cvtColor(sharp, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=max(0.5, contrast), tileGridSize=(8, 8))
    l_enh = clahe.apply(l_chan)
    l_gamma = np.power(l_enh.astype(np.float32) / 255.0, 1.15)
    l_final = np.clip(l_gamma * 255.0, 0, 255).astype(np.uint8)
    base = cv2.cvtColor(cv2.merge([l_final, a_chan, b_chan]), cv2.COLOR_LAB2BGR)
    return base, build_edge_vignette(out_w, out_h, strength=vignette_strength)


def blink_curve(t, blink_times=(3.25, 6.10), duration=0.28):
    """Returns natural blink closure in [0.0, 1.0] at timestamp t (seconds)."""
    val = 0.0
    close_end = duration * 0.36
    hold_end = duration * 0.50
    open_len = max(1e-5, duration - hold_end)

    for bt in blink_times:
        dt = t - bt
        if 0.0 <= dt <= duration:
            if dt < close_end:
                p = dt / max(1e-5, close_end)
                val = max(val, p * p * (3.0 - 2.0 * p))
            elif dt < hold_end:
                val = max(val, 1.0)
            else:
                p = 1.0 - (dt - hold_end) / open_len
                val = max(val, p * p * (3.0 - 2.0 * p))
    return float(np.clip(val, 0.0, 1.0))


def apply_blink(frame, blink, eyes_cfg, lid_tex, x_grid, y_grid):
    """Applies smooth feathered upper-eyelid closure and lash line shadow."""
    if blink <= 0.001:
        return frame
    h, _ = frame.shape[:2]
    out = frame.astype(np.float32).copy()

    for cx, rx, y_mid, h_up, h_bot, tilt_y in eyes_cfg:
        u = (x_grid - cx) / rx
        inside_x = np.abs(u) < 1.0
        env = np.where(inside_x, np.power(np.maximum(0.0, 1.0 - u * u), 0.8), 0.0)
        y_base = y_mid + tilt_y * u
        y_top = y_base - 1.25 * h_up * env
        y_up = y_base - h_up * env
        y_close = y_base + 0.80 * h_bot * env
        y_lid = y_up + blink * (y_close - y_up)

        src_y = np.clip(y_base - 1.60 * h_up * env + (y_grid - y_top) * 0.12, 0, h - 1)
        sampled_skin = cv2.remap(
            lid_tex, x_grid, src_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )

        raw_mask = ((y_grid >= y_top) & (y_grid <= y_lid) & inside_x & (env > 0.05)).astype(np.float32)
        alpha = cv2.GaussianBlur(raw_mask, (19, 13), 4.5) * np.clip(blink * 1.15, 0.0, 1.0)
        lid_shade = 1.03 + 0.08 * np.sin(
            np.clip((y_grid - y_top) / np.maximum(1.0, y_lid - y_top), 0.0, 1.0) * np.pi
        )
        out = out * (1.0 - alpha[:, :, None]) + (sampled_skin * lid_shade[:, :, None]) * alpha[:, :, None]

        lash_dist = np.abs(y_grid - y_lid)
        lash_dark = 1.0 - 0.50 * blink * env * np.exp(-0.5 * (lash_dist / 2.8) ** 2)
        out = out * np.where(inside_x & (env > 0.05), lash_dark, 1.0)[:, :, None]

    return np.clip(out, 0, 255).astype(np.uint8)


def detect_eye_centers(img):
    """Attempts automatic Haar-cascade detection of left and right eye centers."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    roi = gray[y : y + int(h * 0.65), x : x + w]
    eyes = eye_cascade.detectMultiScale(roi, 1.1, 4)
    if len(eyes) < 2:
        return None
    centers = sorted(
        [(float(x + ex + ew / 2.0), float(y + ey + eh / 2.0)) for (ex, ey, ew, eh) in eyes[:4]],
        key=lambda pt: pt[0],
    )
    return centers[0], centers[-1]


def render_eyes_media(
    image_path,
    out_image="eyes.png",
    out_video="eyes.mp4",
    left_eye=None,
    right_eye=None,
    duration=8.0,
    fps=30.0,
    scale=12.6,
    enable_blink=True,
    vignette_strength=1.3,
    contrast=1.9,
    sharpness=0.55,
):
    """Generates enhanced eyes.png and animated H.264 eyes.mp4 from a portrait photo."""
    if duration <= 0 or fps <= 0 or scale <= 0:
        raise ValueError("duration, fps, and scale must be positive numbers.")
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    if left_eye is None or right_eye is None:
        detected = detect_eye_centers(img)
        if detected is None:
            raise ValueError("Could not auto-detect eyes; pass --left-eye X Y and --right-eye X Y.")
        left_eye, right_eye = detected

    for target in (out_image, out_video):
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)

    out_w, out_h = 900, 390
    base, vig = extract_straight_eyes(
        img,
        left_eye,
        right_eye,
        out_w=out_w,
        out_h=out_h,
        scale=scale,
        vignette_strength=vignette_strength,
        contrast=contrast,
        sharpness=sharpness,
    )

    eyes_still = np.clip(base.astype(np.float32) * vig, 0, 255).astype(np.uint8)
    cv2.imwrite(out_image, eyes_still)

    lid_tex = cv2.GaussianBlur(base, (45, 25), 14.0).astype(np.float32)
    y_grid, x_grid = np.mgrid[0:out_h, 0:out_w].astype(np.float32)

    glow_mask = np.zeros((out_h, out_w), dtype=np.float32)
    for cx, cy in [(226.0, 218.0), (674.0, 219.0)]:
        d2 = ((x_grid - cx) / 28.0) ** 2 + ((y_grid - cy) / 20.0) ** 2
        glow_mask += np.exp(-0.5 * d2)
    glow_mask = np.clip(glow_mask, 0.0, 1.0)[:, :, None]

    total_frames = int(fps * duration)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        temp_mp4 = tmp.name

    try:
        writer = cv2.VideoWriter(temp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
        for i in range(total_frames):
            t = i / fps
            phase = 2.0 * np.pi * (t / duration)
            b = blink_curve(t, blink_times=blink_times) if enable_blink else 0.0
            frame = apply_blink(base, b, DEFAULT_EYES_CFG, lid_tex, x_grid, y_grid)

            gleam = 1.0 + (1.0 - b) * (0.06 * np.sin(2.0 * phase) + 0.04) * glow_mask
            frame_f = np.clip(frame.astype(np.float32) * gleam, 0, 255)

            zoom = 1.0 + 0.025 * (0.5 - 0.5 * np.cos(phase))
            mat_z = cv2.getRotationMatrix2D((out_w / 2.0, out_h / 2.0), 0.0, zoom)
            mat_z[0, 2] += 1.8 * np.sin(phase)
            mat_z[1, 2] += 2.5 * np.sin(2.0 * phase)
            zoomed = cv2.warpAffine(
                frame_f, mat_z, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )

            out_frame = np.clip(zoomed * vig, 0, 255).astype(np.uint8)
            writer.write(out_frame)
        writer.release()

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-i", temp_mp4,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                out_video,
            ],
            check=True,
        )
    finally:
        if os.path.exists(temp_mp4):
            try:
                os.remove(temp_mp4)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Extract and animate eyes from a portrait photo.")
    parser.add_argument("image", help="Path to source portrait photo")
    parser.add_argument("--left-eye", type=float, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--right-eye", type=float, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--out-dir", default="", help="Optional directory for generated image and video.")
    parser.add_argument("--out-image", default="eyes.png")
    parser.add_argument("--out-video", default="eyes.mp4")
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--scale", type=float, default=12.6)
    parser.add_argument("--no-blink", action="store_true", help="Disable natural blink animation.")
    parser.add_argument("--vignette-strength", type=float, default=1.3, help="Edge vignette exponent (0 disables).")
    parser.add_argument("--contrast", type=float, default=1.9, help="CLAHE local contrast clip limit.")
    parser.add_argument("--sharpness", type=float, default=0.55, help="Unsharp mask strength.")
    parser.add_argument("--blink-times", type=float, nargs="+", default=[3.25, 6.10], help="Blink timestamps (s).")
    args = parser.parse_args()

    out_image = os.path.join(args.out_dir, os.path.basename(args.out_image)) if args.out_dir else args.out_image
    out_video = os.path.join(args.out_dir, os.path.basename(args.out_video)) if args.out_dir else args.out_video
    render_eyes_media(
        args.image,
        out_image=out_image,
        out_video=out_video,
        left_eye=tuple(args.left_eye) if args.left_eye else None,
        right_eye=tuple(args.right_eye) if args.right_eye else None,
        duration=args.duration,
        fps=args.fps,
        scale=args.scale,
        enable_blink=not args.no_blink,
        vignette_strength=args.vignette_strength,
        contrast=args.contrast,
        sharpness=args.sharpness,
        blink_times=tuple(args.blink_times),
    )
    print(f"Saved {args.out_image} and {args.out_video}")


if __name__ == "__main__":
    main()
