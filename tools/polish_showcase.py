#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LyricSync Pro Showcase Studio v2 — 4 phong cách edit × 6 bảng màu đa dạng (100% không chữ watermark, đồng bộ nhịp nhạc FFT thật):
  Styles (--style):
    1. apple3d     — 3D Keynote: nghiêng phối cảnh 3D thật, vệt sáng mặt kính, 3 góc máy đổi nhịp, bokeh mịn.
    2. neonbass    — Neon Bass Equalizer: 44 cột sóng nhạc FFT nhảy theo bass thật + nắp đỉnh phát sáng, giật nhịp kick, tia lửa bay.
    3. cinemafocus — Cinema Glass Reflection: nền tự mờ điện ảnh, phản chiếu mặt kính lật ngược dưới chân thẻ, đèn spotlight quét.
    4. prismstage  — Prism Stage & Ripples: ánh sáng sân khấu quét chéo, vòng sóng âm lan tỏa theo bass, đổi màu chuyển sắc mượt.
  Themes (--theme):
    auto | cyber | aurora | arctic | sakura | sunset | prism
"""

from __future__ import annotations

import argparse
import colorsys
import io
import json
import math
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

APP_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(TOOLS_DIR))
from core.audio import check_ffmpeg
from video_accel import build_encoder_args, detect_video_hardware


# 6 bảng màu đa dạng (mỗi bảng gồm 4 góc nền + 2 màu ánh sáng chính + 1 màu viền nhấn)
THEMES: Dict[str, dict] = {
    "arctic": {
        "label": "Arctic",
        "bg": ((7, 16, 36), (14, 34, 68), (6, 12, 26), (18, 48, 86)),
        "c1": (56, 189, 248),    # Ice Sky Blue
        "c2": (59, 130, 246),    # Royal Cobalt
        "c3": (224, 242, 254),   # Silver Ice
        "rim": (125, 211, 252),
    },
    "cyber": {
        "label": "Cyber",
        "bg": ((18, 8, 32), (8, 22, 44), (30, 8, 34), (6, 32, 44)),
        "c1": (236, 72, 153),    # Hot Neon Magenta
        "c2": (6, 182, 212),     # Electric Cyan
        "c3": (168, 85, 247),    # Neon Violet
        "rim": (244, 114, 182),
    },
    "aurora": {
        "label": "Aurora",
        "bg": ((6, 22, 28), (18, 14, 46), (6, 28, 24), (24, 12, 48)),
        "c1": (16, 185, 129),    # Emerald Mint
        "c2": (139, 92, 246),    # Electric Violet
        "c3": (45, 212, 191),    # Bright Aqua
        "rim": (52, 211, 153),
    },
    "sakura": {
        "label": "Sakura",
        "bg": ((28, 10, 24), (26, 16, 46), (20, 8, 22), (44, 18, 34)),
        "c1": (244, 114, 182),   # Sakura Rose
        "c2": (192, 132, 252),   # Soft Lavender
        "c3": (251, 191, 36),    # Champagne Gold
        "rim": (249, 168, 212),
    },
    "sunset": {
        "label": "Sunset",
        "bg": ((14, 14, 34), (42, 16, 30), (10, 12, 26), (56, 24, 16)),
        "c1": (251, 113, 133),   # Coral Pink
        "c2": (249, 115, 22),    # Sunset Orange
        "c3": (250, 204, 21),    # Golden Yellow
        "rim": (253, 186, 116),
    },
    "prism": {
        "label": "Prism",
        "bg": ((10, 14, 30), (22, 12, 36), (8, 20, 28), (28, 14, 34)),
        "c1": (56, 189, 248),
        "c2": (236, 72, 153),
        "c3": (52, 211, 153),
        "rim": (196, 181, 253),
        "dynamic": True,
    },
}

DEFAULT_STYLE_THEME: Dict[str, str] = {
    "apple3d": "arctic",
    "neonbass": "cyber",
    "cinemafocus": "aurora",
    "prismstage": "prism",
}


def hsv_rgb(h: float, s: float, v: float) -> Tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def parse_hex_rgb(hex_str: str, fallback: Tuple[int, int, int] = (56, 189, 248)) -> Tuple[int, int, int]:
    s = (hex_str or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return fallback
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return fallback


def build_theme_spec(theme_name: str, custom_colors: Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = None) -> dict:
    if theme_name == "custom" and custom_colors is not None:
        c1, c2 = custom_colors
        c3 = lerp_rgb(c1, c2, 0.5)
        c3 = (min(255, int(c3[0] * 1.15 + 32)), min(255, int(c3[1] * 1.15 + 32)), min(255, int(c3[2] * 1.15 + 32)))
        rim = (min(255, int(c1[0] * 0.72 + 75)), min(255, int(c1[1] * 0.72 + 75)), min(255, int(c1[2] * 0.72 + 75)))
        bg = (
            (max(6, int(c1[0] * 0.14)), max(6, int(c1[1] * 0.14)), max(10, int(c1[2] * 0.16))),
            (max(6, int(c2[0] * 0.16)), max(8, int(c2[1] * 0.16)), max(12, int(c2[2] * 0.18))),
            (max(6, int(c2[0] * 0.11)), max(6, int(c2[1] * 0.11)), max(10, int(c2[2] * 0.14))),
            (max(8, int(c1[0] * 0.18)), max(8, int(c1[1] * 0.18)), max(12, int(c1[2] * 0.20))),
        )
        return {"label": "Custom", "bg": bg, "c1": c1, "c2": c2, "c3": c3, "rim": rim, "dynamic": False}
    return THEMES.get(theme_name, THEMES["arctic"])


def theme_colors_at(theme_spec: dict, t: float) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    if theme_spec.get("dynamic"):
        base_h = (t * 0.085) % 1.0
        c1 = hsv_rgb(base_h, 0.85, 0.98)
        c2 = hsv_rgb(base_h + 0.34, 0.85, 0.98)
        c3 = hsv_rgb(base_h + 0.66, 0.78, 1.00)
        rim = hsv_rgb(base_h + 0.16, 0.65, 1.00)
        return c1, c2, c3, rim
    return theme_spec["c1"], theme_spec["c2"], theme_spec["c3"], theme_spec["rim"]


def lerp_rgb(a: Tuple[int, int, int], b: Tuple[int, int, int], f: float) -> Tuple[int, int, int]:
    f = max(0.0, min(1.0, f))
    return (
        int(a[0] + (b[0] - a[0]) * f),
        int(a[1] + (b[1] - a[1]) * f),
        int(a[2] + (b[2] - a[2]) * f),
    )


def probe_video(src: Path, ffprobe: str) -> Tuple[int, int, float, float]:
    res = subprocess.run(
        [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(src)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(res.stdout)
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    w, h = int(vs["width"]), int(vs["height"])
    dur = float(info["format"]["duration"])
    num, den = vs.get("r_frame_rate", "30/1").split("/")
    fps = float(num) / max(1.0, float(den))
    return w, h, dur, fps


def analyze_audio_features(src: Path, ffmpeg: str, total_frames: int, fps: int, n_bars: int = 44) -> Tuple[np.ndarray, np.ndarray]:
    """Trích năng lượng bass & phổ FFT 44 dải tần trực tiếp từ audio thật."""
    sr = 16000
    cmd = [ffmpeg, "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    if len(raw) < 3200:
        return np.zeros(total_frames, dtype=np.float32), np.zeros((total_frames, n_bars), dtype=np.float32)

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    win = 1024
    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    edges = np.geomspace(45.0, 6500.0, n_bars + 1)
    bin_masks = []
    for b in range(n_bars):
        idx = np.where((freqs >= edges[b]) & (freqs < edges[b + 1]))[0]
        if len(idx) == 0:
            idx = np.array([min(len(freqs) - 1, max(1, int(edges[b] / (sr / win))))])
        bin_masks.append(idx)

    bass_idx = np.where((freqs >= 40.0) & (freqs <= 190.0))[0]
    spec = np.zeros((total_frames, n_bars), dtype=np.float32)
    bass = np.zeros(total_frames, dtype=np.float32)

    for f in range(total_frames):
        center = int((f / float(fps)) * sr)
        s0 = max(0, center - win // 2)
        seg = samples[s0 : s0 + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        mag = np.abs(np.fft.rfft(seg * hann))
        bass[f] = float(np.mean(mag[bass_idx])) if len(bass_idx) else 0.0
        for b, idx in enumerate(bin_masks):
            spec[f, b] = float(np.mean(mag[idx]))

    b_p95 = max(1e-5, float(np.percentile(bass, 95)))
    bass = np.clip(bass / b_p95, 0.0, 1.25)
    bass_smooth = np.zeros_like(bass)
    cur = 0.0
    for i in range(len(bass)):
        cur = bass[i] if bass[i] > cur else (cur * 0.84 + bass[i] * 0.16)
        bass_smooth[i] = cur

    s_p95 = max(1e-5, float(np.percentile(spec, 96)))
    spec = np.clip(np.power(spec / s_p95, 0.72), 0.0, 1.0)
    for i in range(1, total_frames):
        spec[i] = np.maximum(spec[i], spec[i - 1] * 0.78)

    return bass_smooth, spec


def detect_ui_content_box(sample_rgb: np.ndarray) -> Tuple[int, int, int, int]:
    """Tự phát hiện khung UI tối (bỏ viền đen 2 bên + cắt sạch thanh cuộn trắng bên phải)."""
    h, w, _ = sample_rgb.shape
    gray = sample_rgb.mean(axis=2)
    mask = gray > 12.0
    xs = np.where(mask.mean(axis=0) > 0.12)[0]
    ys = np.where(mask.mean(axis=1) > 0.12)[0]
    x0 = int(xs[0]) if len(xs) else 0
    x1 = int(xs[-1]) + 1 if len(xs) else w
    y0 = int(ys[0]) if len(ys) else 0
    y1 = int(ys[-1]) + 1 if len(ys) else h

    right_zone = sample_rgb[y0:y1, max(x0, x1 - int((x1 - x0) * 0.06)):x1]
    if right_zone.size > 0:
        bright_col = (right_zone.mean(axis=2) > 175).mean(axis=0)
        sb_cols = np.where(bright_col > 0.25)[0]
        if len(sb_cols) > 0:
            cut_px = right_zone.shape[1] - int(sb_cols[0]) + max(6, int(w * 0.005))
            x1 = max(x0 + 200, x1 - cut_px)

    pad = max(2, int(min(w, h) * 0.002))
    return min(x0 + pad, w - 10), min(y0 + pad, h - 10), max(x0 + 100, x1 - pad), max(y0 + 100, y1 - pad)


def find_perspective_coeffs(src_pts: List[Tuple[float, float]], dst_pts: List[Tuple[float, float]]) -> Tuple[float, ...]:
    matrix = []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        matrix.append([dx, dy, 1, 0, 0, 0, -sx * dx, -sx * dy])
        matrix.append([0, 0, 0, dx, dy, 1, -sy * dx, -sy * dy])
    A = np.array(matrix, dtype=np.float64)
    B = np.array([v for pt in src_pts for v in pt], dtype=np.float64)
    return tuple(np.linalg.solve(A, B).tolist())


def warp_card_3d(
    card_rgba: Image.Image,
    out_w: int,
    out_h: int,
    yaw_deg: float,
    pitch_deg: float,
    scale: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> Image.Image:
    cw, ch = card_rgba.size
    hw, hh = (cw * scale) * 0.5, (ch * scale) * 0.5
    corners_3d = [(-hw, -hh, 0.0), (hw, -hh, 0.0), (hw, hh, 0.0), (-hw, hh, 0.0)]

    ry, rx = math.radians(yaw_deg), math.radians(pitch_deg)
    cy, sy = math.cos(ry), math.sin(ry)
    cx, sx = math.cos(rx), math.sin(rx)
    focal = float(out_w) * 1.45

    dst_pts = []
    for x, y, z in corners_3d:
        x1 = x * cy + z * sy
        z1 = -x * sy + z * cy
        y2 = y * cx - z1 * sx
        z2 = y * sx + z1 * cx
        persp = focal / max(200.0, focal + z2)
        dst_pts.append((out_w * 0.5 + shift_x + x1 * persp, out_h * 0.5 + shift_y + y2 * persp))

    src_pts = [(0.0, 0.0), (float(cw), 0.0), (float(cw), float(ch)), (0.0, float(ch))]
    coeffs = find_perspective_coeffs(src_pts, dst_pts)
    return card_rgba.transform((out_w, out_h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BILINEAR)


def build_gradient_q(ow: int, oh: int, corners) -> np.ndarray:
    tl, tr, bl, br = corners
    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    u = xx / float(max(1, ow - 1))
    v = yy / float(max(1, oh - 1))
    top = np.array(tl, np.float32) * (1.0 - u[..., None]) + np.array(tr, np.float32) * u[..., None]
    bot = np.array(bl, np.float32) * (1.0 - u[..., None]) + np.array(br, np.float32) * u[..., None]
    return top * (1.0 - v[..., None]) + bot * v[..., None]


def make_card_masks(cw: int, ch: int, radius: int) -> Tuple[Image.Image, np.ndarray]:
    m2 = Image.new("L", (cw * 2, ch * 2), 0)
    ImageDraw.Draw(m2).rounded_rectangle((0, 0, cw * 2 - 1, ch * 2 - 1), radius=radius * 2, fill=255)
    alpha_img = m2.resize((cw, ch), Image.Resampling.LANCZOS)

    b2 = Image.new("L", (cw * 2, ch * 2), 0)
    ImageDraw.Draw(b2).rounded_rectangle((1, 1, cw * 2 - 2, ch * 2 - 2), radius=radius * 2, outline=255, width=5)
    border = (np.asarray(b2.resize((cw, ch), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0)[..., None]
    return alpha_img, border


def apply_drop_shadow(canvas: Image.Image, mask_alpha: Image.Image, out_w: int, out_h: int, shift_y: int = 24, strength: float = 0.72) -> None:
    """Đổ bóng mượt C-native (tính trên 1/4 độ phân giải, không bao giờ bị lặp mép trên)."""
    ow, oh = out_w // 4, out_h // 4
    s_q = mask_alpha.resize((ow, oh), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=10))
    dy = max(1, shift_y // 4)
    shifted = Image.new("L", (ow, oh), 0)
    shifted.paste(s_q, (0, dy))
    arr = (np.asarray(shifted, dtype=np.float32) * strength).astype(np.uint8)
    shd_full = Image.fromarray(arr, mode="L").resize((out_w, out_h), Image.Resampling.BILINEAR)
    canvas.paste((0, 0, 0, 255), (0, 0), shd_full)


def prepare_video_meta(input_path: Path, preview_fps: int = 30) -> dict:
    """Đọc thông số video + bắt khung UI + phân tích nhịp bass/FFT một lần để xem trước siêu nhanh."""
    ffmpeg, ffprobe = check_ffmpeg()
    src_w, src_h, dur, src_fps = probe_video(input_path, ffprobe)
    mid_cmd = [
        ffmpeg, "-v", "error", "-ss", f"{dur * 0.35:.2f}", "-i", str(input_path),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    sample_rgb = np.frombuffer(subprocess.run(mid_cmd, capture_output=True, check=True).stdout, dtype=np.uint8).reshape((src_h, src_w, 3))
    cx0, cy0, cx1, cy1 = detect_ui_content_box(sample_rgb)
    n_prev = max(1, int(round(dur * preview_fps)))
    bass_prev, spec_prev = analyze_audio_features(input_path, ffmpeg, n_prev, preview_fps, n_bars=44)
    return {
        "src_w": src_w,
        "src_h": src_h,
        "dur": dur,
        "src_fps": src_fps,
        "crop": (cx0, cy0, cx1, cy1),
        "preview_fps": preview_fps,
        "bass_prev": bass_prev,
        "spec_prev": spec_prev,
    }


def _build_composer(
    style: str,
    theme_spec: dict,
    crop_w: int,
    crop_h: int,
    dur: float,
    out_w: int,
    out_h: int,
    out_fps: int,
    bass_env: np.ndarray,
    spec_env: np.ndarray,
    time_offset: float = 0.0,
    env_fps: Optional[int] = None,
):
    total_env = max(1, len(bass_env))
    eff_env_fps = float(env_fps or out_fps)
    max_cw = int(out_w * (0.78 if style == "neonbass" else 0.85))
    max_ch = int(out_h * (0.72 if style == "neonbass" else 0.82))
    fit_s = min(max_cw / float(crop_w), max_ch / float(crop_h))
    card_w = max(64, int(round(crop_w * fit_s)) // 2 * 2)
    card_h = max(64, int(round(crop_h * fit_s)) // 2 * 2)
    radius = max(10, int(min(card_w, card_h) * 0.028))
    card_alpha_img, card_border = make_card_masks(card_w, card_h, radius)
    scale_ratio = out_w / 1920.0

    ow, oh = max(64, out_w // 4), max(36, out_h // 4)
    oy, ox = np.mgrid[0:oh, 0:ow].astype(np.float32)
    ou, ov = ox / float(ow), oy / float(oh)
    base_bg_q = build_gradient_q(ow, oh, theme_spec["bg"])

    s_yy = np.linspace(0.0, 1.0, card_h, dtype=np.float32)[:, None]
    s_xx = np.linspace(0.0, 1.0, card_w, dtype=np.float32)[None, :]
    sheen_diag = s_xx * 0.78 + s_yy * 0.35

    rng = np.random.default_rng({"apple3d": 42, "neonbass": 77, "cinemafocus": 99, "prismstage": 133}.get(style, 55))
    n_pts = 32 if style in ("apple3d", "cinemafocus") else 46
    pts_x = rng.uniform(0.02, 0.98, n_pts)
    pts_y = rng.uniform(0.0, 1.0, n_pts)
    pts_spd = rng.uniform(0.03, 0.11, n_pts)
    pts_rad = rng.uniform(2.5, 9.5 if style == "apple3d" else 7.0, n_pts) * scale_ratio
    pts_hue = rng.uniform(0.0, 1.0, n_pts)

    def compose_pil(idx: int, raw: bytes) -> Image.Image:
        t = time_offset + (idx / float(out_fps))
        env_idx = int(round(t * eff_env_fps))
        f_clamped = min(total_env - 1, max(0, env_idx))
        bass = float(bass_env[f_clamped])
        bars = spec_env[f_clamped]
        c1, c2, c3, rim_rgb = theme_colors_at(theme_spec, t)
        c1_f = np.array(c1, np.float32)
        c2_f = np.array(c2, np.float32)
        c3_f = np.array(c3, np.float32)
        rim_f = np.array(rim_rgb, np.float32)

        card_rgb = np.frombuffer(raw, dtype=np.uint8).reshape((card_h, card_w, 3)).astype(np.float32)

        orange = np.clip((card_rgb[..., 0] - card_rgb[..., 2] - 55.0) / 135.0, 0.0, 1.0)
        g_sm = Image.fromarray((orange * 255).astype(np.uint8)).resize((max(16, card_w // 4), max(16, card_h // 4)), Image.Resampling.BILINEAR)
        g_bl = g_sm.filter(ImageFilter.GaussianBlur(radius=max(3, int(6 * scale_ratio)))).resize((card_w, card_h), Image.Resampling.BILINEAR)
        g_arr = (np.asarray(g_bl, np.float32) / 255.0)[..., None]
        card_lit = np.clip(card_rgb + g_arr * (c1_f * 0.35 + np.array([65.0, 35.0, 15.0], np.float32)) * (1.0 + 0.45 * bass), 0.0, 255.0)

        if style in ("apple3d", "cinemafocus", "prismstage"):
            period = 3.8 if style != "cinemafocus" else 4.8
            phase = (t % period) / period
            if phase <= 0.44:
                pos = -0.35 + (phase / 0.44) * 1.75
                band = np.exp(-((sheen_diag - pos) ** 2) / 0.0055) * 36.0
                card_lit = np.clip(card_lit + band[..., None], 0.0, 255.0)

        rim_strength = (0.48 + 0.32 * bass) if style in ("neonbass", "prismstage") else (0.42 + 0.16 * bass)
        card_lit = card_lit * (1.0 - card_border * rim_strength) + rim_f * (card_border * rim_strength)
        card_rgba = Image.fromarray(card_lit.astype(np.uint8), "RGB").convert("RGBA")
        card_rgba.putalpha(card_alpha_img)

        if style == "apple3d":
            o1 = np.exp(-(((ou - (0.28 + 0.22 * math.sin(t * 0.72))) * 1.45) ** 2 + ((ov - (0.35 + 0.16 * math.cos(t * 0.55))) * 1.3) ** 2) * 2.2) * (0.42 + 0.28 * bass)
            o2 = np.exp(-(((ou - (0.76 - 0.18 * math.cos(t * 0.62))) * 1.45) ** 2 + ((ov - (0.68 - 0.14 * math.sin(t * 0.52))) * 1.3) ** 2) * 2.2) * (0.34 + 0.22 * bass)
            bg_q = np.clip(base_bg_q + o1[..., None] * c1_f * 0.85 + o2[..., None] * c2_f * 0.75, 0, 255).astype(np.uint8)
            canvas = Image.fromarray(bg_q, "RGB").resize((out_w, out_h), Image.Resampling.BILINEAR).convert("RGBA")

            layer = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(layer)
            for k in range(n_pts):
                px_k = int(((pts_x[k] + 0.02 * math.sin(t * 0.6 + k)) % 1.0) * out_w)
                py_k = int(((pts_y[k] - t * pts_spd[k]) % 1.0) * out_h)
                rad = pts_rad[k] * (0.85 + 0.35 * bass)
                cc = c1 if pts_hue[k] > 0.45 else c3
                dr.ellipse((px_k - rad, py_k - rad, px_k + rad, py_k + rad), fill=(cc[0], cc[1], cc[2], 78))
            canvas.alpha_composite(layer)

            intro = min(1.0, t / 0.85)
            ease = 1.0 - (1.0 - intro) ** 3
            if t < 4.0:
                yaw = -18.0 * (1.0 - ease) - 7.5 + 3.5 * math.sin(t * 0.9)
                pitch = 10.0 * (1.0 - ease) + 2.2 * math.cos(t * 0.7)
                scale = (0.86 + 0.14 * ease) * (1.0 + 0.025 * bass)
                sx, sy = 0.0, (1.0 - ease) * 65.0 * scale_ratio
            elif t < 8.4:
                p = min(1.0, (t - 4.0) / 0.55)
                ep = 1.0 - (1.0 - p) ** 3
                yaw = -4.0 * (1.0 - ep) + (6.5 + 2.5 * math.sin((t - 4.0) * 1.1)) * ep
                pitch = 1.8 * (1.0 - ep) - 2.2 * ep
                scale = 1.0 + 0.24 * ep + 0.03 * bass
                sx, sy = 24.0 * ep * scale_ratio, 125.0 * ep * scale_ratio
            else:
                p = min(1.0, (t - 8.4) / 0.65)
                ep = 1.0 - (1.0 - p) ** 3
                yaw = 6.5 * (1.0 - ep) + (-5.0 + 2.5 * math.sin((t - 8.4) * 1.0)) * ep
                pitch = -2.2 * (1.0 - ep) + 1.5 * ep
                scale = 1.24 - 0.22 * ep + 0.025 * bass
                sx, sy = 24.0 * (1.0 - ep) * scale_ratio, 125.0 * (1.0 - ep) * scale_ratio

            warped = warp_card_3d(card_rgba, out_w, out_h, yaw, pitch, scale, shift_x=sx, shift_y=sy)
            apply_drop_shadow(canvas, warped.getchannel("A"), out_w, out_h, shift_y=max(8, int(26 * scale_ratio)), strength=0.72)
            canvas.alpha_composite(warped)

        elif style == "neonbass":
            o1 = np.exp(-(((ou - 0.16) * 1.35) ** 2 + ((ov - (0.35 + 0.16 * math.sin(t))) * 1.3) ** 2) * 2.2) * (0.46 + 0.50 * bass)
            o2 = np.exp(-(((ou - 0.84) * 1.35) ** 2 + ((ov - (0.65 + 0.16 * math.cos(t))) * 1.3) ** 2) * 2.2) * (0.42 + 0.46 * bass)
            bg_q = np.clip(base_bg_q + o1[..., None] * c1_f + o2[..., None] * c2_f, 0, 255).astype(np.uint8)
            canvas = Image.fromarray(bg_q, "RGB").resize((out_w, out_h), Image.Resampling.BILINEAR).convert("RGBA")

            layer = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(layer)
            bar_gap = max(3, int(round(8 * scale_ratio)))
            total_eq_w = int(out_w * 0.86)
            bw = max(4, (total_eq_w - bar_gap * (len(bars) - 1)) // len(bars))
            x_start = (out_w - (bw * len(bars) + bar_gap * (len(bars) - 1))) // 2
            y_base = out_h - max(12, int(26 * scale_ratio))
            for bi, val in enumerate(bars):
                bh = int((14 + val * 165) * scale_ratio)
                bx = x_start + bi * (bw + bar_gap)
                frac = bi / float(max(1, len(bars) - 1))
                col = lerp_rgb(c1, c3, frac * 2.0) if frac < 0.5 else lerp_rgb(c3, c2, (frac - 0.5) * 2.0)
                dr.rounded_rectangle((bx, y_base - bh, bx + bw, y_base), radius=max(2, int(5 * scale_ratio)), fill=(col[0], col[1], col[2], 235))
                cap_gap = max(2, int(4 * scale_ratio))
                cap_h = max(2, int(6 * scale_ratio))
                dr.rounded_rectangle((bx, y_base - bh - cap_gap - cap_h, bx + bw, y_base - bh - cap_gap), radius=max(1, int(2 * scale_ratio)), fill=(255, 255, 255, 200))

            for k in range(n_pts):
                px_k = int(((pts_x[k] + 0.04 * math.sin(t * 1.4 + k)) % 1.0) * out_w)
                py_k = int(((pts_y[k] - t * (pts_spd[k] * 1.8)) % 1.0) * out_h)
                rad = pts_rad[k] * (0.7 + 0.65 * bass)
                cc = c1 if pts_hue[k] > 0.48 else c2
                dr.ellipse((px_k - rad, py_k - rad, px_k + rad, py_k + rad), fill=(cc[0], cc[1], cc[2], 145))
            canvas.alpha_composite(layer)

            yaw = 4.6 * math.sin(t * 1.45)
            pitch = 1.8 * math.cos(t * 1.2) - 1.5 * bass
            scale = 0.94 + 0.065 * bass
            shake_x = math.sin(t * 18.0) * 4.5 * max(0.0, bass - 0.55) * scale_ratio
            shake_y = (-68.0 + math.cos(t * 15.0) * 4.5 * max(0.0, bass - 0.55)) * scale_ratio

            warped = warp_card_3d(card_rgba, out_w, out_h, yaw, pitch, scale, shift_x=shake_x, shift_y=shake_y)
            apply_drop_shadow(canvas, warped.getchannel("A"), out_w, out_h, shift_y=max(8, int(20 * scale_ratio)), strength=0.76)
            canvas.alpha_composite(warped)

        elif style == "cinemafocus":
            bg_live = Image.fromarray(card_lit.astype(np.uint8)).resize((ow, oh), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=max(8, int(16 * scale_ratio))))
            bg_live_q = np.asarray(bg_live, np.float32) * 0.36
            sp_x = 0.50 + 0.16 * math.sin(t * 0.55)
            spot1 = np.exp(-(((ou - sp_x) * 1.7) ** 2 + ((ov - 0.10) * 1.15) ** 2) * 2.0) * (0.45 + 0.25 * bass)
            spot2 = np.exp(-(((ou - (1.0 - sp_x)) * 1.6) ** 2 + ((ov - 0.85) * 1.3) ** 2) * 2.0) * (0.35 + 0.22 * bass)
            bg_q = np.clip(base_bg_q * 0.82 + bg_live_q + spot1[..., None] * c1_f * 0.85 + spot2[..., None] * c2_f * 0.80, 0, 255).astype(np.uint8)
            canvas = Image.fromarray(bg_q, "RGB").resize((out_w, out_h), Image.Resampling.BILINEAR).convert("RGBA")

            layer = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(layer)
            for k in range(n_pts):
                px_k = int(((pts_x[k] + 0.03 * math.sin(t * 0.5 + k)) % 1.0) * out_w)
                py_k = int(((pts_y[k] - t * pts_spd[k] * 0.7) % 1.0) * out_h)
                rad = pts_rad[k] * 0.75
                cc = c1 if pts_hue[k] > 0.5 else c2
                dr.ellipse((px_k - rad, py_k - rad, px_k + rad, py_k + rad), fill=(cc[0], cc[1], cc[2], 105))
            prog = min(1.0, t / max(0.1, dur))
            bar_y = out_h - max(10, int(18 * scale_ratio))
            bar_h = max(3, int(5 * scale_ratio))
            x0_b, x1_b = int(out_w * 0.12), int(out_w * 0.88)
            dr.rounded_rectangle((x0_b, bar_y, x1_b, bar_y + bar_h), radius=3, fill=(255, 255, 255, 42))
            dr.rounded_rectangle((x0_b, bar_y, int(x0_b + (x1_b - x0_b) * prog), bar_y + bar_h), radius=3, fill=(c1[0], c1[1], c1[2], 235))
            canvas.alpha_composite(layer)

            scale = 0.87 + 0.045 * math.sin(t * 0.65) + 0.02 * bass
            sw, sh = int(round(card_w * scale)), int(round(card_h * scale))
            card_sc = card_rgba.resize((sw, sh), Image.Resampling.BILINEAR)
            px = max(0, (out_w - sw) // 2 + int(math.sin(t * 0.55) * 18 * scale_ratio))
            py = max(0, int((out_h - sh) * 0.38) + int(math.cos(t * 0.48) * 8 * scale_ratio))

            ref_h = min(int(160 * scale_ratio), sh // 4)
            ref_strip = card_sc.crop((0, sh - ref_h, sw, sh)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            r_alpha = np.asarray(ref_strip.getchannel("A"), np.float32)
            fade = np.linspace(0.42, 0.0, ref_h, dtype=np.float32)[:, None]
            ref_strip.putalpha(Image.fromarray((r_alpha * fade).astype(np.uint8), "L"))
            canvas.alpha_composite(ref_strip, (px, py + sh + max(3, int(6 * scale_ratio))))

            full_mask = Image.new("L", (out_w, out_h), 0)
            full_mask.paste(card_sc.getchannel("A"), (px, py))
            apply_drop_shadow(canvas, full_mask, out_w, out_h, shift_y=max(8, int(22 * scale_ratio)), strength=0.72)
            canvas.alpha_composite(card_sc, (px, py))

        else:  # prismstage
            beam1 = np.exp(-(((ou * 0.72 + ov * 0.55) - (0.48 + 0.28 * math.sin(t * 0.85))) ** 2) / 0.018) * (0.42 + 0.38 * bass)
            beam2 = np.exp(-(((ou * 0.72 - ov * 0.55) - (0.16 + 0.28 * math.cos(t * 0.72))) ** 2) / 0.020) * (0.36 + 0.34 * bass)
            halo = np.exp(-(((ou - 0.5) * 1.4) ** 2 + ((ov - 0.5) * 1.4) ** 2) * 2.6) * (0.28 + 0.42 * bass)
            bg_q = np.clip(
                base_bg_q * 0.75 + beam1[..., None] * c1_f + beam2[..., None] * c2_f + halo[..., None] * c3_f * 0.7,
                0, 255,
            ).astype(np.uint8)
            canvas = Image.fromarray(bg_q, "RGB").resize((out_w, out_h), Image.Resampling.BILINEAR).convert("RGBA")

            layer = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(layer)
            for ring_i in range(3):
                rp = (t * 0.52 + ring_i / 3.0) % 1.0
                grow = 1.02 + rp * 0.24
                rw, rh = int(card_w * 0.90 * grow), int(card_h * 0.90 * grow)
                rx0, ry0 = (out_w - rw) // 2, (out_h - rh) // 2
                alpha_r = int((1.0 - rp) ** 1.4 * (110 + 95 * bass))
                rc = c1 if ring_i == 0 else (c2 if ring_i == 1 else c3)
                dr.rounded_rectangle((rx0, ry0, rx0 + rw, ry0 + rh), radius=radius + int(rp * 32 * scale_ratio), outline=(rc[0], rc[1], rc[2], alpha_r), width=max(2, int(3 * scale_ratio)))

            for k in range(n_pts):
                px_k = int(((pts_x[k] + 0.03 * math.sin(t * 0.9 + k)) % 1.0) * out_w)
                py_k = int(((pts_y[k] - t * pts_spd[k] * 1.2) % 1.0) * out_h)
                rad = pts_rad[k] * (0.8 + 0.5 * bass)
                cc = c1 if pts_hue[k] < 0.35 else (c2 if pts_hue[k] < 0.7 else c3)
                dr.ellipse((px_k - rad, py_k - rad, px_k + rad, py_k + rad), fill=(cc[0], cc[1], cc[2], 118))

            prog = min(1.0, t / max(0.1, dur))
            bar_y = out_h - max(8, int(16 * scale_ratio))
            bar_h = max(2, int(4 * scale_ratio))
            x0_b, x1_b = int(out_w * 0.15), int(out_w * 0.85)
            dr.rounded_rectangle((x0_b, bar_y, x1_b, bar_y + bar_h), radius=2, fill=(255, 255, 255, 42))
            dr.rounded_rectangle((x0_b, bar_y, int(x0_b + (x1_b - x0_b) * prog), bar_y + bar_h), radius=2, fill=(c1[0], c1[1], c1[2], 235))
            canvas.alpha_composite(layer)

            yaw = 8.0 * math.sin(t * 0.85)
            pitch = 3.2 * math.cos(t * 0.68)
            scale = 0.90 + 0.045 * bass + 0.025 * math.sin(t * 0.6)
            warped = warp_card_3d(card_rgba, out_w, out_h, yaw, pitch, scale, shift_x=math.sin(t * 0.7) * 16.0 * scale_ratio, shift_y=-6.0 * scale_ratio)
            apply_drop_shadow(canvas, warped.getchannel("A"), out_w, out_h, shift_y=max(8, int(24 * scale_ratio)), strength=0.72)
            canvas.alpha_composite(warped)

        return canvas.convert("RGB")

    return card_w, card_h, compose_pil


def render_preview_jpeg(
    input_path: Path,
    style: str = "apple3d",
    theme: str = "auto",
    time_sec: float = 2.0,
    custom_colors: Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = None,
    meta: Optional[dict] = None,
    out_w: int = 960,
    out_h: int = 540,
) -> bytes:
    """Render 1 khung hình xem trước cực nhanh (~0.2s) đúng 100% với bản xuất thật."""
    if theme == "auto" or (theme != "custom" and theme not in THEMES):
        theme = DEFAULT_STYLE_THEME.get(style, "arctic")
    theme_spec = build_theme_spec(theme, custom_colors)
    if meta is None:
        meta = prepare_video_meta(input_path)

    cx0, cy0, cx1, cy1 = meta["crop"]
    crop_w, crop_h = cx1 - cx0, cy1 - cy0
    dur = float(meta["dur"])
    t_clamped = max(0.0, min(max(0.0, dur - 0.05), float(time_sec)))
    prev_fps = int(meta["preview_fps"])
    idx = int(round(t_clamped * prev_fps))

    card_w, card_h, compose_pil = _build_composer(
        style=style,
        theme_spec=theme_spec,
        crop_w=crop_w,
        crop_h=crop_h,
        dur=dur,
        out_w=out_w,
        out_h=out_h,
        out_fps=prev_fps,
        bass_env=meta["bass_prev"],
        spec_env=meta["spec_prev"],
    )

    ffmpeg, _ = check_ffmpeg()
    cmd = [
        ffmpeg, "-v", "error", "-ss", f"{t_clamped:.3f}", "-i", str(input_path),
        "-frames:v", "1",
        "-vf", f"crop={crop_w}:{crop_h}:{cx0}:{cy0},scale={card_w}:{card_h}:flags=lanczos",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    if len(raw) < card_w * card_h * 3:
        raise RuntimeError("Khong doc duoc khung hinh xem truoc.")
    img = compose_pil(idx, raw[: card_w * card_h * 3])
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _make_gpu_composer(
    style: str,
    theme_spec: dict,
    crop_w: int,
    crop_h: int,
    dur: float,
    out_w: int,
    out_h: int,
    out_fps: int,
    bass_env: np.ndarray,
    spec_env: np.ndarray,
    time_offset: float = 0.0,
    env_fps: Optional[int] = None,
):
    from gpu_compositor import GPUFrameComposer

    max_cw = int(out_w * (0.78 if style == "neonbass" else 0.85))
    max_ch = int(out_h * (0.72 if style == "neonbass" else 0.82))
    fit_s = min(max_cw / float(crop_w), max_ch / float(crop_h))
    card_w = max(64, int(round(crop_w * fit_s)) // 2 * 2)
    card_h = max(64, int(round(crop_h * fit_s)) // 2 * 2)
    radius = max(10, int(min(card_w, card_h) * 0.028))
    card_alpha_img, card_border = make_card_masks(card_w, card_h, radius)

    comp = GPUFrameComposer(
        style=style,
        theme_spec=theme_spec,
        crop_w=crop_w,
        crop_h=crop_h,
        dur=dur,
        out_w=out_w,
        out_h=out_h,
        out_fps=out_fps,
        bass_env=bass_env,
        spec_env=spec_env,
        card_alpha_img=card_alpha_img,
        card_border_np=card_border,
        theme_colors_fn=theme_colors_at,
        lerp_rgb_fn=lerp_rgb,
        time_offset=time_offset,
        env_fps=env_fps,
    )
    return card_w, card_h, comp.compose_bytes


def render_preview_clip(
    input_path: Path,
    output_path: Path,
    style: str = "apple3d",
    theme: str = "auto",
    start_sec: float = 0.0,
    clip_dur: float = 4.0,
    custom_colors: Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = None,
    meta: Optional[dict] = None,
    out_w: int = 854,
    out_h: int = 480,
    out_fps: int = 24,
    device: str = "auto",
) -> Path:
    """Xuất siêu nhanh đoạn video xem trước có chuyển động + âm thanh thật (tự dùng GPU nếu có)."""
    if theme == "auto" or (theme != "custom" and theme not in THEMES):
        theme = DEFAULT_STYLE_THEME.get(style, "arctic")
    theme_spec = build_theme_spec(theme, custom_colors)
    if meta is None:
        meta = prepare_video_meta(input_path)

    hw = detect_video_hardware()
    use_gpu = (device == "gpu") or (device == "auto" and hw.compute == "cuda")

    cx0, cy0, cx1, cy1 = meta["crop"]
    crop_w, crop_h = cx1 - cx0, cy1 - cy0
    dur = float(meta["dur"])
    t_start = max(0.0, min(max(0.0, dur - 1.0), float(start_sec)))
    actual_dur = min(float(clip_dur), max(0.5, dur - t_start))

    if use_gpu:
        card_w, card_h, compose_fn = _make_gpu_composer(
            style=style, theme_spec=theme_spec, crop_w=crop_w, crop_h=crop_h, dur=dur,
            out_w=out_w, out_h=out_h, out_fps=out_fps,
            bass_env=meta["bass_prev"], spec_env=meta["spec_prev"],
            time_offset=t_start, env_fps=int(meta["preview_fps"]),
        )
    else:
        card_w, card_h, compose_pil = _build_composer(
            style=style, theme_spec=theme_spec, crop_w=crop_w, crop_h=crop_h, dur=dur,
            out_w=out_w, out_h=out_h, out_fps=out_fps,
            bass_env=meta["bass_prev"], spec_env=meta["spec_prev"],
            time_offset=t_start, env_fps=int(meta["preview_fps"]),
        )
        compose_fn = lambda i, b: compose_pil(i, b).tobytes()

    ffmpeg, _ = check_ffmpeg()
    dec_cmd = [
        ffmpeg, "-v", "error", "-ss", f"{t_start:.3f}", "-t", f"{actual_dur:.3f}", "-i", str(input_path),
        "-vf", f"fps={out_fps},crop={crop_w}:{crop_h}:{cx0}:{cy0},scale={card_w}:{card_h}:flags=fast_bilinear",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    enc_v_args = build_encoder_args(hw, preview_fast=True) if device != "cpu" else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p"]
    enc_cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", str(out_fps), "-i", "pipe:0",
        "-ss", f"{t_start:.3f}", "-t", f"{actual_dur:.3f}", "-i", str(input_path),
        "-map", "0:v:0", "-map", "1:a:0?",
        *enc_v_args,
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
        "-shortest", str(output_path),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=card_w * card_h * 3 * 4)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=out_w * out_h * 3 * 4)
    frame_bytes_len = card_w * card_h * 3

    idx = 0
    if use_gpu:
        while True:
            chunk = dec.stdout.read(frame_bytes_len)
            if len(chunk) < frame_bytes_len:
                break
            enc.stdin.write(compose_fn(idx, chunk))
            idx += 1
    else:
        batch_size = 16
        with ThreadPoolExecutor(max_workers=hw.cpu_workers) as pool:
            while True:
                raws = []
                for _ in range(batch_size):
                    chunk = dec.stdout.read(frame_bytes_len)
                    if len(chunk) < frame_bytes_len:
                        break
                    raws.append((idx, chunk))
                    idx += 1
                if not raws:
                    break
                for f in [pool.submit(compose_fn, i, b) for i, b in raws]:
                    enc.stdin.write(f.result())

    dec.stdout.close()
    dec.wait()
    enc.stdin.close()
    enc.wait()
    return output_path


def render_showcase_style(
    input_path: Path,
    output_path: Path,
    style: str = "apple3d",
    theme: str = "auto",
    out_w: int = 1920,
    out_h: int = 1080,
    out_fps: int = 60,
    custom_colors: Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    device: str = "auto",
) -> Path:
    t0 = time.perf_counter()
    if theme == "auto" or (theme != "custom" and theme not in THEMES):
        theme = DEFAULT_STYLE_THEME.get(style, "arctic")
    theme_spec = build_theme_spec(theme, custom_colors)

    hw = detect_video_hardware()
    use_gpu = (device == "gpu") or (device == "auto" and hw.compute == "cuda")

    ffmpeg, ffprobe = check_ffmpeg()
    src_w, src_h, dur, _ = probe_video(input_path, ffprobe)
    total_frames = max(1, int(round(dur * out_fps)))
    mode_tag = hw.label if use_gpu else f"CPU {hw.cpu_workers} workers ({hw.encoder_label if device != 'cpu' else 'x264'})"
    print(f"[{style}/{theme}] [{mode_tag}] Input {src_w}x{src_h} ({dur:.2f}s) -> {out_w}x{out_h}@{out_fps}fps...", flush=True)

    bass_env, spec_env = analyze_audio_features(input_path, ffmpeg, total_frames, out_fps, n_bars=44)

    mid_cmd = [
        ffmpeg, "-v", "error", "-ss", f"{dur * 0.35:.2f}", "-i", str(input_path),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    sample_rgb = np.frombuffer(subprocess.run(mid_cmd, capture_output=True, check=True).stdout, dtype=np.uint8).reshape((src_h, src_w, 3))
    cx0, cy0, cx1, cy1 = detect_ui_content_box(sample_rgb)
    crop_w, crop_h = cx1 - cx0, cy1 - cy0

    if use_gpu:
        card_w, card_h, compose_fn = _make_gpu_composer(
            style=style, theme_spec=theme_spec, crop_w=crop_w, crop_h=crop_h, dur=dur,
            out_w=out_w, out_h=out_h, out_fps=out_fps, bass_env=bass_env, spec_env=spec_env,
        )
    else:
        card_w, card_h, compose_pil = _build_composer(
            style=style, theme_spec=theme_spec, crop_w=crop_w, crop_h=crop_h, dur=dur,
            out_w=out_w, out_h=out_h, out_fps=out_fps, bass_env=bass_env, spec_env=spec_env,
        )
        compose_fn = lambda i, b: compose_pil(i, b).tobytes()

    dec_cmd = [
        ffmpeg, "-v", "error",
        *(["-hwaccel", hw.hw_decode] if (hw.hw_decode and device != "cpu") else []),
        "-i", str(input_path),
        "-vf", f"fps={out_fps},crop={crop_w}:{crop_h}:{cx0}:{cy0},scale={card_w}:{card_h}:flags=bilinear",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    enc_v_args = build_encoder_args(hw, preview_fast=False) if device != "cpu" else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p"]
    enc_cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", str(out_fps), "-i", "pipe:0",
        "-i", str(input_path),
        "-map", "0:v:0", "-map", "1:a:0?",
        *enc_v_args,
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        "-shortest", str(output_path),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=card_w * card_h * 3 * 8)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=out_w * out_h * 3 * 8)
    frame_bytes_len = card_w * card_h * 3

    idx = 0
    if use_gpu:
        # Chạy song song 3 tầng: Đọc decode -> Ghép GPU CUDA -> Ghi NVENC/encode (không bao giờ để GPU chờ pipe)
        in_q: queue.Queue = queue.Queue(maxsize=6)
        out_q: queue.Queue = queue.Queue(maxsize=6)

        def reader():
            f_i = 0
            while True:
                chunk = dec.stdout.read(frame_bytes_len)
                if len(chunk) < frame_bytes_len:
                    break
                in_q.put((f_i, chunk))
                f_i += 1
            in_q.put(None)

        def writer():
            while True:
                item = out_q.get()
                if item is None:
                    break
                enc.stdin.write(item)

        t_rd = threading.Thread(target=reader, daemon=True)
        t_wr = threading.Thread(target=writer, daemon=True)
        t_rd.start()
        t_wr.start()
        while True:
            item = in_q.get()
            if item is None:
                break
            f_i, chunk = item
            out_q.put(compose_fn(f_i, chunk))
            idx = f_i + 1
            if progress_cb is not None and (idx % 12 == 0 or idx == total_frames):
                progress_cb(min(idx, total_frames), total_frames)
        out_q.put(None)
        t_rd.join()
        t_wr.join()
    else:
        batch_size = 16
        with ThreadPoolExecutor(max_workers=hw.cpu_workers) as pool:
            while True:
                raws = []
                for _ in range(batch_size):
                    chunk = dec.stdout.read(frame_bytes_len)
                    if len(chunk) < frame_bytes_len:
                        break
                    raws.append((idx, chunk))
                    idx += 1
                if not raws:
                    break
                for f in [pool.submit(compose_fn, i, b) for i, b in raws]:
                    enc.stdin.write(f.result())
                if progress_cb is not None:
                    progress_cb(min(idx, total_frames), total_frames)

    dec.stdout.close()
    dec.wait()
    enc.stdin.close()
    enc.wait()
    if progress_cb is not None:
        progress_cb(total_frames, total_frames)
    elapsed = time.perf_counter() - t0
    print(f"[{style}/{theme}] DONE {idx} frames in {elapsed:.1f}s ({idx/max(0.1,elapsed):.1f} fps) -> {output_path}", flush=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="LyricSync Pro Showcase Studio v2 (tu nhan dien GPU/CPU, 4 phong cach x 6+ bang mau)")
    parser.add_argument("input", help="File video (.mp4/.mov)")
    parser.add_argument("-o", "--output", help="File MP4 dau ra (bo trong = tu dat ten)")
    parser.add_argument("--style", default="apple3d", choices=["apple3d", "neonbass", "cinemafocus", "prismstage", "all"])
    parser.add_argument("--theme", default="auto", choices=["auto", "arctic", "cyber", "aurora", "sakura", "sunset", "prism", "custom"])
    parser.add_argument("--c1", default="#38bdf8", help="Mau chinh khi --theme custom")
    parser.add_argument("--c2", default="#ec4899", help="Mau phu khi --theme custom")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"])
    args = parser.parse_args()

    inp = Path(args.input).resolve()
    styles = ["apple3d", "neonbass", "cinemafocus", "prismstage"] if args.style == "all" else [args.style]
    suffix_map = {
        "apple3d": "Mau1_Apple3D",
        "neonbass": "Mau2_NeonBass",
        "cinemafocus": "Mau3_CinemaGlass",
        "prismstage": "Mau4_PrismStage",
    }
    custom_cols = (parse_hex_rgb(args.c1), parse_hex_rgb(args.c2)) if args.theme == "custom" else None

    for st in styles:
        th = DEFAULT_STYLE_THEME[st] if args.theme == "auto" else args.theme
        label = "Custom" if th == "custom" else THEMES[th]["label"]
        if args.output and len(styles) == 1:
            out = Path(args.output).resolve()
        else:
            out = inp.with_name(f"{inp.stem}_{suffix_map[st]}_{label}.mp4")
        render_showcase_style(
            inp, out, style=st, theme=th, out_w=args.width, out_h=args.height,
            out_fps=args.fps, custom_colors=custom_cols, device=args.device,
        )


if __name__ == "__main__":
    main()
