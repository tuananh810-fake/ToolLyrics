#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tự động nhận diện phần cứng xử lý video (đa nền tảng, sẵn sàng đóng gói app/web):
  - Compute (ghép hiệu ứng): NVIDIA CUDA (PyTorch GPU) -> fallback CPU đa luồng
  - Video Encoder (FFmpeg): thử encode 1 khung hình thật theo thứ tự:
      h264_nvenc (NVIDIA) -> h264_amf (AMD) -> h264_qsv (Intel) -> h264_videotoolbox (macOS) -> libx264 (CPU)
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
from core.audio import check_ffmpeg


@dataclass(frozen=True)
class VideoHardware:
    compute: str          # "cuda" | "cpu"
    gpu_name: str         # e.g. "RTX 4060 Laptop GPU" or ""
    vram_gb: float
    encoder: str          # "h264_nvenc" | "h264_amf" | "h264_qsv" | "h264_videotoolbox" | "libx264"
    encoder_label: str    # "NVENC" | "AMF" | "QSV" | "VideoToolbox" | "CPU x264"
    hw_decode: Optional[str]  # "cuda" | "d3d11va" | None
    cpu_cores: int
    cpu_workers: int
    label: str            # Nhãn gọn hiển thị trên UI

    def to_dict(self) -> dict:
        return asdict(self)


def _probe_ffmpeg_encoder(ffmpeg: str, codec: str, extra_args: List[str]) -> bool:
    """Thử encode thật 1 khung hình 128x128 để chắc chắn driver GPU hoạt động 100%."""
    cmd = [
        ffmpeg, "-v", "error",
        "-f", "lavfi", "-i", "color=c=black:s=320x240:r=30:d=0.05",
        "-frames:v", "1",
        "-c:v", codec,
        *extra_args,
        "-f", "null", "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=6)
        return res.returncode == 0
    except Exception:
        return False


def _detect_cuda() -> Tuple[bool, str, float]:
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram = round(props.total_memory / (1024 ** 3), 1)
            short = name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip()
            return True, short, vram
    except Exception:
        pass
    return False, "", 0.0


@lru_cache(maxsize=1)
def detect_video_hardware() -> VideoHardware:
    ffmpeg, _ = check_ffmpeg()
    cpu_cores = os.cpu_count() or 4
    cpu_workers = min(12, max(2, cpu_cores - 2))

    has_cuda, gpu_name, vram_gb = _detect_cuda()

    candidates = [
        ("h264_nvenc", "NVENC", ["-preset", "p4", "-pix_fmt", "yuv420p"], "cuda"),
        ("h264_amf", "AMF", ["-pix_fmt", "yuv420p"], "d3d11va"),
        ("h264_qsv", "QSV", ["-pix_fmt", "nv12"], "d3d11va"),
        ("h264_videotoolbox", "VideoToolbox", ["-pix_fmt", "yuv420p"], None),
    ]

    chosen_enc = "libx264"
    chosen_label = "CPU x264"
    hw_decode: Optional[str] = None

    for codec, lbl, probe_args, dec_mode in candidates:
        if _probe_ffmpeg_encoder(ffmpeg, codec, probe_args):
            chosen_enc = codec
            chosen_label = lbl
            hw_decode = dec_mode if (dec_mode != "cuda" or has_cuda) else None
            break

    compute = "cuda" if has_cuda else "cpu"
    if has_cuda and chosen_enc != "libx264":
        label = f"GPU {gpu_name} · CUDA + {chosen_label}"
    elif has_cuda:
        label = f"GPU {gpu_name} · CUDA"
    elif chosen_enc != "libx264":
        label = f"GPU {chosen_label} · {cpu_cores} luồng CPU"
    else:
        label = f"CPU {cpu_cores} luồng · x264"

    return VideoHardware(
        compute=compute,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        encoder=chosen_enc,
        encoder_label=chosen_label,
        hw_decode=hw_decode,
        cpu_cores=cpu_cores,
        cpu_workers=cpu_workers,
        label=label,
    )


def build_encoder_args(hw: VideoHardware, preview_fast: bool = False) -> List[str]:
    """Tạo bộ tham số FFmpeg encoder tối ưu cho phần cứng đã dò được."""
    enc = hw.encoder
    if enc == "h264_nvenc":
        preset = "p1" if preview_fast else "p4"
        cq = "23" if preview_fast else "18"
        return ["-c:v", "h264_nvenc", "-preset", preset, "-rc", "vbr", "-cq", cq, "-b:v", "0", "-pix_fmt", "yuv420p"]
    if enc == "h264_amf":
        qual = "speed" if preview_fast else "balanced"
        qp = "23" if preview_fast else "18"
        return ["-c:v", "h264_amf", "-quality", qual, "-rc", "cqp", "-qp_i", qp, "-qp_p", qp, "-pix_fmt", "yuv420p"]
    if enc == "h264_qsv":
        q = "24" if preview_fast else "19"
        return ["-c:v", "h264_qsv", "-global_quality", q, "-pix_fmt", "yuv420p"]
    if enc == "h264_videotoolbox":
        br = "3500k" if preview_fast else "10000k"
        return ["-c:v", "h264_videotoolbox", "-b:v", br, "-pix_fmt", "yuv420p"]
    preset = "ultrafast" if preview_fast else "veryfast"
    crf = "22" if preview_fast else "17"
    return ["-c:v", "libx264", "-preset", preset, "-crf", crf, "-pix_fmt", "yuv420p"]
