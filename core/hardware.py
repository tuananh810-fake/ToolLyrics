#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tự động nhận diện phần cứng (NVIDIA GPU / CPU đa luồng) và tối ưu cấu hình chạy."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class HardwareProfile:
    device: str                 # "cuda" | "cpu"
    device_label: str           # Tên ngắn gọn hiển thị UI
    gpu_name: Optional[str]     # Tên GPU nếu phát hiện
    gpu_vram_gb: Optional[float]
    cuda_available: bool
    torch_version: str
    cpu_threads: int
    whisper_compute: str        # "float16" | "int8"
    whisper_default_model: str  # "medium" trên GPU | "small" trên CPU
    ctc_fp16: bool
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _probe_nvidia_smi() -> tuple[Optional[str], Optional[float]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None
    try:
        res = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None, None
        first = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        name = parts[0] if parts else None
        vram_gb = round(float(parts[1]) / 1024.0, 1) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else None
        return name, vram_gb
    except Exception:
        return None, None


_CACHED_PROFILE: Optional[HardwareProfile] = None


def detect_hardware(force_refresh: bool = False) -> HardwareProfile:
    """Phát hiện GPU NVIDIA / CPU và áp dụng tối ưu luồng PyTorch ngay lập tức."""
    global _CACHED_PROFILE
    if _CACHED_PROFILE is not None and not force_refresh:
        return _CACHED_PROFILE

    cpu_count = os.cpu_count() or 4
    cpu_threads = max(2, min(cpu_count, 16))
    smi_name, smi_vram = _probe_nvidia_smi()

    cuda_ok = False
    torch_ver = "unknown"
    gpu_name = smi_name
    gpu_vram = smi_vram

    try:
        import torch

        torch_ver = str(torch.__version__)
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            # Đăng ký thư mục DLL CUDA đi kèm PyTorch (cublas64_12, cudnn64_9) để Faster-Whisper/CTranslate2 dùng được GPU
            torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
            if os.path.isdir(torch_lib):
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(torch_lib)
                    except OSError:
                        pass
                cur_path = os.environ.get("PATH", "")
                if torch_lib not in cur_path:
                    os.environ["PATH"] = torch_lib + os.pathsep + cur_path

            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram = round(props.total_memory / (1024 ** 3), 1)
        else:
            # Tối ưu số luồng CPU khi chạy không GPU
            torch.set_num_threads(max(2, cpu_count - 2 if cpu_count > 4 else cpu_count))
    except Exception:
        pass

    if cuda_ok:
        short_gpu = (gpu_name or "NVIDIA GPU").replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
        vram_txt = f" {gpu_vram}GB" if gpu_vram else ""
        profile = HardwareProfile(
            device="cuda",
            device_label=f"GPU {short_gpu}{vram_txt}",
            gpu_name=gpu_name,
            gpu_vram_gb=gpu_vram,
            cuda_available=True,
            torch_version=torch_ver,
            cpu_threads=cpu_threads,
            whisper_compute="float16",
            whisper_default_model="medium" if (gpu_vram or 0) >= 6.0 else "small",
            ctc_fp16=True,
            note="Đang tăng tốc GPU CUDA cho Demucs, Whisper và CTC Alignment.",
        )
    else:
        note = (
            f"Phát hiện {smi_name} nhưng PyTorch đang bản CPU — chạy 0_Cai_Dat.bat để bật tăng tốc GPU."
            if smi_name
            else f"Đang tối ưu đa luồng CPU ({cpu_threads} luồng)."
        )
        profile = HardwareProfile(
            device="cpu",
            device_label=f"CPU {cpu_threads} luồng",
            gpu_name=smi_name,
            gpu_vram_gb=smi_vram,
            cuda_available=False,
            torch_version=torch_ver,
            cpu_threads=cpu_threads,
            whisper_compute="int8",
            whisper_default_model="small",
            ctc_fp16=False,
            note=note,
        )

    _CACHED_PROFILE = profile
    return profile
