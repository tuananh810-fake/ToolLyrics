# AGENTS.md — ToolLyrics (LyricSync Studio)

## Overview
Local **20ms Word-Level Lyric Forced Alignment, Multi-Song Mashup Filter & Dual-Vocal Overlap Studio** (Python + FastAPI + PyTorch CUDA/CPU + FFmpeg, 0 API keys required).

## Key Entry Points
- `app.py` — LyricSync Studio Web UI (`http://127.0.0.1:8088`) & CLI (`--cli`).
- `core/hardware.py` — Auto-detects NVIDIA CUDA GPU / multi-core CPU.
- `core/audio.py` — FFmpeg audio decoding & Demucs (`htdemucs`) vocal isolation.
- `core/lyric_lookup.py` — 3-layer zero-API-key audio-only recovery (`ShazamIO` + `LRCLIB` + multi-window Smith-Waterman).
- `core/smart_mix.py` — Unlimited multi-song remix/mashup lyric extractor & unsung-lyric trimmer.
- `core/aligner.py` — Wav2Vec2 CTC 20ms forced aligner + Vietnamese singing Whisper (`vi-lyrics-large-v2-ct2`).
- `core/verifier.py` — 6-check verification gate with per-track monotonicity for dual-track (`track: 1` / `track: 2`).
- `core/pipeline.py` — End-to-end orchestration & cached ~0.4s GPU re-alignment.

## Run & Verify Commands
- Install deps: `0_Cai_Dat.bat` (or `pip install torch torchaudio` + `pip install -r requirements.txt`).
- Launch Web UI: `.venv\Scripts\python.exe app.py`
- CLI sync test: `.venv\Scripts\python.exe app.py --cli <audio> [--lyrics <txt|lrc>]`

## Boundaries
- Never commit `.venv/`, `outputs/`, `Music/`, audio binaries, or model caches.
- Keep `static/` framework-free vanilla HTML/CSS/JS aligned with OKLCH tokens in `DESIGN.md`.
- Preserve per-track monotonicity for dual-track (`||` / `[v2]`) overlap lyrics across `smart_mix.py`, `aligner.py`, and `verifier.py`.
