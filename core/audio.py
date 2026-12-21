#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Xử lý âm thanh: FFmpeg auto-PATH, trích WAV 16kHz, Demucs GPU/CPU, đường bao RMS & sóng âm."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np

from .hardware import HardwareProfile, detect_hardware


def check_ffmpeg() -> Tuple[str, str]:
    """Tìm ffmpeg & ffprobe; trên Windows tự nạp lại PATH từ Registry nếu mới cài qua winget."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if (not ffmpeg or not ffprobe) and sys.platform == "win32":
        try:
            import winreg  # type: ignore

            extra_paths: List[str] = []
            for hive, subkey in (
                (winreg.HKEY_CURRENT_USER, r"Environment"),
                (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
            ):
                try:
                    with winreg.OpenKey(hive, subkey) as k:
                        val, _ = winreg.QueryValueEx(k, "Path")
                        if val:
                            extra_paths.extend(p.strip() for p in val.split(";") if p.strip())
                except OSError:
                    pass
            if extra_paths:
                cur = os.environ.get("PATH", "")
                os.environ["PATH"] = ";".join(dict.fromkeys([*extra_paths, *(p for p in cur.split(";") if p)]))
                ffmpeg = shutil.which("ffmpeg")
                ffprobe = shutil.which("ffprobe")
        except Exception:
            pass
    if not ffmpeg or not ffprobe:
        raise RuntimeError(
            "Không tìm thấy FFmpeg trong PATH. Hãy cài bằng lệnh: winget install Gyan.FFmpeg"
        )
    return ffmpeg, ffprobe


def extract_wav_16k(media_path: Path, out_wav: Path) -> Path:
    ffmpeg, _ = check_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-i", str(media_path),
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if res.returncode != 0 or not out_wav.exists():
        raise RuntimeError(f"FFmpeg lỗi khi tách WAV 16kHz:\n{res.stderr[-400:]}")
    return out_wav


def extract_preview_audio(media_path: Path, out_m4a: Path) -> Path:
    ffmpeg, _ = check_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-i", str(media_path),
        "-vn", "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(out_m4a),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if res.returncode == 0 and out_m4a.exists():
        return out_m4a
    out_mp3 = out_m4a.with_suffix(".mp3")
    cmd2 = [ffmpeg, "-y", "-i", str(media_path), "-vn", "-b:a", "128k", str(out_mp3)]
    res2 = subprocess.run(cmd2, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if res2.returncode == 0 and out_mp3.exists():
        return out_mp3
    raise RuntimeError(f"Không thể tạo file âm thanh nghe thử:\n{res.stderr[-400:]}")


def read_wav_float32(wav_path: Path) -> Tuple[np.ndarray, int, float]:
    """Đọc file WAV 16kHz mono bằng thư viện chuẩn Python (tránh xung đột PyAV/torchaudio)."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    duration = len(arr) / float(sr) if sr > 0 else 0.0
    return arr, sr, duration


def separate_vocals_demucs(
    wav_16k: Path,
    work_dir: Path,
    hw: HardwareProfile | None = None,
    log_cb: Callable[[str], None] = print,
) -> Tuple[Path, bool]:
    """Tách giọng hát bằng Demucs trên GPU (nếu có CUDA) hoặc CPU đa luồng."""
    vocals_16k = work_dir / "vocals_16k.wav"
    if vocals_16k.exists() and vocals_16k.stat().st_size > 16000:
        log_cb("Dùng lại track giọng hát sạch đã tách sẵn.")
        return vocals_16k, True

    hw = hw or detect_hardware()
    out_dir = work_dir / "demucs_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_cb(f"Đang tách giọng hát Demucs trên {hw.device_label}...")

    cmd = [
        sys.executable, "-m", "demucs",
        "-n", "htdemucs",
        "--two-stems=vocals",
        "-d", hw.device,
        "-j", str(min(4, hw.cpu_threads)),
        "-o", str(out_dir),
        str(wav_16k),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if res.returncode != 0 and hw.device == "cuda":
        # Nếu VRAM thiếu, tự động fallback sang CPU
        log_cb("GPU không đủ VRAM cho Demucs — tự chuyển sang CPU...")
        cmd[cmd.index("-d") + 1] = "cpu"
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")

    if res.returncode != 0:
        log_cb("Cảnh báo: Không chạy được Demucs, tiếp tục bằng âm thanh gốc.")
        return wav_16k, False

    cands = list(out_dir.rglob("vocals.wav"))
    if not cands:
        log_cb("Cảnh báo: Không tìm thấy vocals.wav, tiếp tục bằng âm thanh gốc.")
        return wav_16k, False

    extract_wav_16k(cands[0], vocals_16k)
    log_cb("Tách giọng hát sạch hoàn tất.")
    return vocals_16k, True


def compute_rms_envelope(samples: np.ndarray, sr: int = 16000, hop_ms: int = 10) -> Tuple[np.ndarray, float]:
    hop = max(1, int(sr * hop_ms / 1000.0))
    win = hop * 2
    if len(samples) < win:
        return np.zeros(1, dtype=np.float32), hop / float(sr)
    n_steps = (len(samples) - win) // hop + 1
    # Tính nhanh bằng stride view thay vì vòng lặp Python
    frames = np.lib.stride_tricks.sliding_window_view(samples, win)[::hop][:n_steps]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)
    return rms, hop / float(sr)


def compute_waveform_peaks(samples: np.ndarray, num_bars: int = 420) -> List[float]:
    if len(samples) == 0:
        return [0.0] * num_bars
    chunk = max(1, len(samples) // num_bars)
    trimmed = samples[: chunk * num_bars].reshape(num_bars, chunk)
    peaks = np.max(np.abs(trimmed), axis=1)
    mx = float(np.max(peaks)) if len(peaks) else 1.0
    if mx > 1e-6:
        peaks = peaks / mx
    return [round(float(v), 3) for v in peaks.tolist()]
