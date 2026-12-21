# AGENTS.md — ToolLyrics (LyricSync Studio)

## Overview
All-in-one local **20ms Word-Level Lyric Sync + Multi-Song Mashup + GPU Showcase Video Studio** (Python + FastAPI + PyTorch CUDA/CPU + FFmpeg, 0 API keys required).

## Key Entry Points
- `app.py` — LyricSync Studio web server (`http://127.0.0.1:8088`) & CLI (`--cli`).
- `tools/showcase_studio.py` — Showcase Video Studio web server (`http://127.0.0.1:8766`).
- `tools/polish_showcase.py` — Audio-reactive 4-style × 6+ theme video renderer (CLI + API engine).
- `tools/video_accel.py` & `tools/gpu_compositor.py` — Multi-vendor hardware detector (`CUDA`, `NVENC`, `AMF`, `QSV`, `VideoToolbox`, `x264`) and PyTorch CUDA 3D/glow compositor.
- `core/` — `hardware.py`, `audio.py`, `lyric_lookup.py`, `smart_mix.py`, `aligner.py`, `verifier.py`, `pipeline.py`.

## Run & Verify Commands
- Install deps: `0_Cai_Dat.bat` (or `pip install -r requirements.txt` + PyTorch).
- Launch LyricSync UI: `.venv\Scripts\python.exe app.py`
- CLI sync test: `.venv\Scripts\python.exe app.py --cli <audio> [--lyrics <txt|lrc>]`
- Launch Showcase UI: `.venv\Scripts\python.exe tools\showcase_studio.py`
- Hardware probe check: `.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'tools'); from video_accel import detect_video_hardware; print(detect_video_hardware())"`

## Boundaries
- Never commit `.venv/`, `outputs/`, `Music/`, audio/video binaries, or model caches.
- Keep `static/` and `tools/showcase_ui/` framework-free vanilla HTML/CSS/JS with OKLCH tokens from `DESIGN.md`.
- Preserve per-track monotonicity for dual-track (`track: 1` / `track: 2`, `||`) overlap lyrics across `smart_mix.py`, `aligner.py`, and `verifier.py`.
