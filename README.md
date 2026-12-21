<div align="center">

# LyricSync Studio

**20ms Word-Level Lyric Forced Alignment · Multi-Song Mashup & Dual-Vocal Overlap Engine · GPU Audio-Reactive Showcase Studio**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/Compute-PyTorch%20CUDA%20%2F%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Alignment Precision](https://img.shields.io/badge/Timing-CTC%2020ms%20Word--Level-F59E0B)](#verified-benchmarks)
[![Zero API Keys](https://img.shields.io/badge/Cloud%20API%20Keys-0%20Required%20(100%25%20Local)-10B981)](#three-mode-universal-sync-engine)
[![License: MIT](https://img.shields.io/badge/License-MIT-6366F1)](LICENSE)

*Drop in any song, remix, or multi-track mashup — get verified 20ms word-by-word timestamps (`word_sync.json` / `.lrc`) and render 1080p 60FPS audio-reactive showcase videos locally on your GPU.*

[Demo Video](#-demo-video) · [Capabilities](#-core-capabilities) · [Architecture](#-system-architecture) · [Showcase Gallery](#-showcase-video-studio) · [Benchmarks](#-verified-benchmarks) · [Quick Start](#-quick-start)

</div>

---

## 🎬 Demo Video

> **[Watch Full Demo on YouTube *(Link Updating Soon)*](#)**
>
> *End-to-end walkthrough: Audio-only mashup lyric recovery, dual-track overlapping vocals (`||`), 6-check verification + live 0.4s GPU re-alignment, and 1-click GPU-accelerated Showcase Studio rendering.*

<div align="center">
  <img src="assets/showcase_neonbass_cyber.jpg" alt="LyricSync Studio & Showcase Engine Demo Preview" width="880" />
</div>

---

## ⚡ Why LyricSync Studio?

Standard Whisper or auto-caption tools break on singing vocals, hallucinate Vietnamese lyrics, fail completely on DJ remixes/mashups, and ignore overlapping vocals. **LyricSync Studio** solves the entire pipeline locally with **zero paid API keys**:

| Capability | Typical Whisper / Caption Tools | **LyricSync Studio** |
| :--- | :--- | :--- |
| **Word Timing Precision** | ~150–400ms segment drift | **20ms frame-level Wav2Vec2 CTC** on Demucs-isolated vocals |
| **Vietnamese Singing Accuracy** | High WER, wrong diacritics | **3-Layer Zero-Key Recovery** (`ShazamIO` + `LRCLIB` + `vi-lyrics-large-v2-ct2`) |
| **Remix / Multi-Song Mashups** | Hallucinates or desyncs | **Smart-Mix Smith-Waterman filter** (unlimited songs, auto-cuts unsung parts) |
| **Overlapping Mashup Vocals** | Drops one voice or corrupts order | **Dual-Track Overlap (`track: 1` & `track: 2`, `\|\|`)** with independent monotonicity |
| **Quality Assurance** | Manual spot-checking only | **6-Check Automated Verification Gate** + **0.4s live GPU re-alignment editor** |
| **Showcase Video Export** | External editor required | **Built-in Showcase Studio** (4 styles × 6+ themes, 4s live preview, GPU CUDA/HW encode) |
| **Cost & Privacy** | Cloud subscriptions / API keys | **100% Free & Local** (runs on your NVIDIA/AMD/Intel GPU or CPU) |

---

## 🚀 Core Capabilities

### 1. Three-Mode Universal Sync Engine
- **Exact Lyrics Mode (Audio + Lyrics):** Separates vocals via `Demucs` (`htdemucs`), runs frame-level **Wav2Vec2 CTC forced alignment (20ms stride)**, and locks every word to the exact sung millisecond.
- **Smart Remix & Multi-Song Mashup Mode:** Paste full lyrics from **unlimited songs** (or load multiple `.txt`/`.lrc` files). The Smith-Waterman cross-song extractor (`core/smart_mix.py`) automatically:
  - Cuts every unsung verse/chorus (**0 leaked words** in live 4-song tests),
  - Follows rapid DJ cuts (`Song A → Song B → Song A → Song B`, up to 40 switches),
  - Preserves exact timing across tempo shifts and spliced mashups.
- **Zero-API-Key Audio-Only Mode (Audio Only — No Lyrics Provided):**
  1. **Layer 1 (Exact Track Match):** `ShazamIO` fingerprint + `LRCLIB` duration-verified lookup (`<= 18s` delta).
  2. **Layer 1.5 (Mashup Recovery):** Multi-window staggered `ShazamIO` scanning + filename DJ-tag parsing + multi-song `LRCLIB` lyric pool + iterative Smith-Waterman alignment + mid-line DJ splice trimming.
  3. **Layer 2 (Singing-Specialized ASR):** `kelvinbksoh/whisper-large-v2-vietnamese-lyrics-transcription` converted to **CTranslate2 FP16** with anti-hallucination decoding (`repetition_penalty=1.12`, `no_repeat_ngram_size=3`).

### 2. Dual-Track Overlapping Vocals (`||`)
When a mashup layers two vocals simultaneously, LyricSync Studio supports independent dual lanes:
- **Auto-detects** overlapping residual words and rapid (`<= 5s`) ping-pong vocal interleaving.
- **Manual syntax** (`Main vocal line || Secondary overlapping vocal`) supported both on input and inside the live editor.
- **Per-track monotonic verification** (`track: 1` + `track: 2`), `[v2]` LRC export, and simultaneous dual-lane live readout in the Web UI.

### 3. Automated 6-Check Verification Gate & 0.4s Live Editor
Every alignment passes through a 6-criteria verifier (`core/verifier.py`) checking coverage, per-track monotonicity, boundary integrity, word duration sanity, vocal energy ratio, and confidence distribution before export.
- Click any word chip to audition its exact slice; double-click to edit a word, or open **Edit Full Lyrics** to modify lines/overlaps and **re-align in ~0.4s on GPU** (reusing cached Demucs vocals!).
- Interactive waveform scrubbing, speed control (`0.5×`–`1.5×`), global millisecond offset slider, and one-click `word_sync.json` / `.lrc` export.

### 4. Built-in Showcase Video Studio (Hardware-Accelerated)
Turn any screen recording or raw clip (`.mp4`, `.mov`, `.mkv`, `.webm`) into a polished, audio-reactive **1080p 60FPS** video with zero watermarks:
- **Auto-crops** black sidebars and bright scrollbars automatically.
- **4 Motion Styles:** `Apple 3D` (true 3D perspective + 3 camera cuts + glossy glass sheen), `Neon Bass` (real 44-band FFT audio spectrum visualizer + bass kick shake + sparks), `Cinema Glass` (self-blurred cinema backdrop + inverted mirror floor reflection + spotlight), `Prism Stage` (sweeping volumetric stage beams + 3 concentric bass-reactive ripple rings).
- **6 Curated Palettes + Unlimited Custom 2-Color Picker:** `Arctic Ice`, `Cyber Neon`, `Aurora`, `Sakura Gold`, `Sunset Coral`, `Prism (Live Color-Shifting)`, plus 2 native color pickers.
- **Instant Frame Preview (~0.5s) + 4-Second Moving Video Preview with Audio (~2.2s)** before committing to full export.
- **Multi-Vendor Hardware Auto-Detection (`tools/video_accel.py`):** Performs a real 1-frame smoke probe at startup to select **PyTorch CUDA GPU Compositing (`F.grid_sample` 3D warp)** + **`h264_nvenc` (NVIDIA) → `h264_amf` (AMD) → `h264_qsv` (Intel) → `h264_videotoolbox` (macOS) → `libx264` (CPU)** without driver crashes.

---

## 🏗 System Architecture

```mermaid
flowchart LR
    A["Audio / Mashup Input"] --> B["Demucs Vocal Isolation"]
    B --> C{"Lyrics Provided?"}
    C -- "Yes (Exact)" --> F["Wav2Vec2 CTC 20ms Aligner"]
    C -- "Yes (Remix / Multi-Song)" --> D["Smart-Mix Smith-Waterman Filter"]
    D --> F
    C -- "No (Audio-Only)" --> E["3-Layer Recovery: ShazamIO -> Multi-LRCLIB -> Vi-Lyrics Whisper CT2"]
    E --> F
    F --> G["Dual-Track Overlap Resolver (track 1 & 2)"]
    G --> H["6-Check Verification Gate + 0.4s Live Re-Align"]
    H --> I["word_sync.json / Enhanced .lrc"]
    I --> J["Showcase Video Studio (CUDA GPU + Auto HW Encode)"]
    J --> K["1080p 60FPS Audio-Reactive MP4"]
```

---

## 🎨 Showcase Video Studio

All 4 styles below were rendered directly by the built-in GPU engine (`1920×1080 @ 60FPS`, audio-reactive to the live track, zero watermarks):

| **1. Apple 3D · Arctic Ice** | **2. Neon Bass · Cyber Neon (44-Band FFT)** |
| :---: | :---: |
| <img src="assets/showcase_apple3d_arctic.jpg" alt="Apple 3D Arctic Ice" width="430" /> | <img src="assets/showcase_neonbass_cyber.jpg" alt="Neon Bass Cyber Neon" width="430" /> |
| **3. Cinema Glass · Aurora (Mirror Floor)** | **4. Prism Stage · Live Color-Shifting** |
| <img src="assets/showcase_cinema_aurora.jpg" alt="Cinema Glass Aurora" width="430" /> | <img src="assets/showcase_prism_stage.jpg" alt="Prism Stage Dynamic" width="430" /> |

---

## 📊 Verified Benchmarks

All figures below were measured directly on a Windows laptop with **NVIDIA RTX 4060 Laptop GPU (8 GB VRAM)** and 16-core CPU:

### Lyric Sync & Mashup Accuracy
| Test Scenario | Mode | Measured Result |
| :--- | :--- | :--- |
| **57s Vietnamese SoundCloud Mashup** | Audio-Only (0 API keys) | **100.00% word accuracy** (`0.00% WER`, `127/127` words) |
| **25s Rap Mashup (`Track 06 × Nơi Này Có Anh ATOM`)** | Audio-Only (0 API keys) | **100% exact** on all `95/95` rap words |
| **4-Song Mashup Input (~1,400 words, 2 unsung songs)** | Smart-Mix Filter | **0 leaked words** — exact `127/127` sung words extracted |
| **Rapid `A → B → A → B` 3-in-1 Mashup** | Smart-Mix + Dual-Track | **100% coverage**, clean dual-track overlap alignment |
| **4-Song Vietnamese Singing Corpus (ASR Layer 2)** | `vi-lyrics-large-v2-ct2` | Average WER reduced from **`27.6% → 19.3%`** |
| **In-Place Lyric Edit & Re-Align** | Cached Demucs + GPU CTC | **`~0.4s – 2.0s`** end-to-end |

### Showcase Video Studio Speed (`4K 3840×2160` Input → `1920×1080 @ 60FPS`, 755 Frames)
| Style | CPU Baseline (v1) | CPU Optimized (v2) | **GPU CUDA + HW Encode** | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Apple 3D (1080p 60FPS)** | 106.4s (`7.1 fps`) | 78.3s (`9.6 fps`) | **32.8s (`23.1 fps`)** | **3.2×** |
| **Neon Bass (1080p 60FPS)** | 104.3s (`7.2 fps`) | 61.1s (`12.4 fps`) | **25.3s (`29.9 fps`)** | **4.1×** |
| **4-Second Moving Preview (`480p 24FPS` + Audio)** | — | — | **`2.25s`** | Instant preview |
| **Single-Frame Live Preview (`540p JPEG`)** | — | — | **`0.43s – 0.54s`** | Real-time scrub |

---

## ⚙️ Quick Start

### Prerequisites
- **Python 3.10+** and **FFmpeg** available in `PATH`
- Optional: **NVIDIA GPU (CUDA)** for maximum speed (AMD/Intel hardware encoding and multi-core CPU work automatically out of the box)

### 1. One-Click Install (Windows)
Double-click **`0_Cai_Dat.bat`** — it creates `.venv`, detects NVIDIA GPU to install CUDA-enabled PyTorch (or CPU PyTorch otherwise), and installs all dependencies from `requirements.txt`.

Or install manually on **Windows / macOS / Linux**:
```bash
git clone https://github.com/tuananh810-fake/ToolLyrics.git
cd ToolLyrics
python -m venv .venv
# Activate .venv, then install PyTorch (CUDA or CPU) + dependencies:
pip install torch torchaudio
pip install -r requirements.txt
```

### 2. Launch LyricSync Studio (Word-Level Sync Web UI)
Double-click **`1_Chay_LyricSync.bat`** or run:
```bash
python app.py
```
Opens automatically at `http://127.0.0.1:8088`.

### 3. Launch Showcase Video Studio (1-Click Video Beautifier)
Double-click **`2_Lam_Dep_Video_Showcase.bat`** (or drag-and-drop any video file directly onto it) or run:
```bash
python tools/showcase_studio.py
```
Opens automatically at `http://127.0.0.1:8766`.

### 4. CLI Usage
```bash
# Sync with provided lyrics (.txt or .lrc)
python app.py --cli "song.mp3" --lyrics "song.lrc"

# Audio-only mode (3-layer zero-API-key lyric recovery + 20ms CTC)
python app.py --cli "mashup.mp3"

# Headless Showcase Video render (auto GPU/CPU hardware detection)
python tools/polish_showcase.py "recording.mov" --style neonbass --theme cyber --fps 60
```

---

## 📦 Output Format (`word_sync.json` & Enhanced `.lrc`)

<details>
<summary>View <code>word_sync.json</code> &amp; dual-track <code>[v2]</code> LRC schema</summary>

```json
{
  "song": "mashup_demo",
  "duration": 185.42,
  "has_dual_track": true,
  "verification": {
    "status": "PASS",
    "score": 98,
    "checks": 6
  },
  "lines": [
    {
      "index": 1,
      "track": 1,
      "start": 12.14,
      "end": 14.86,
      "text": "Anh vui đến nỗi nghẹn ngào",
      "words": [
        { "word": "Anh", "start": 12.14, "end": 12.42, "confidence": 0.96, "track": 1 },
        { "word": "vui", "start": 12.44, "end": 12.78, "confidence": 0.94, "track": 1 }
      ]
    },
    {
      "index": 2,
      "track": 2,
      "start": 13.10,
      "end": 15.20,
      "text": "Chờ chút thôi đừng vội đi",
      "words": [
        { "word": "Chờ", "start": 13.10, "end": 13.38, "confidence": 0.91, "track": 2 }
      ]
    }
  ]
}
```

Enhanced `.lrc` output preserves per-word timestamps (`<mm:ss.xx>`) and tags secondary overlapping lines with `[v2]` for full karaoke & video-editor compatibility.

</details>

---

## 🧭 Project Structure

```text
ToolLyrics/
├── app.py                        # LyricSync Studio FastAPI server & CLI (--cli)
├── core/
│   ├── hardware.py               # CUDA GPU / CPU detection for audio AI pipeline
│   ├── audio.py                  # FFmpeg decoding & Demucs vocal separation
│   ├── lyric_lookup.py           # 3-layer zero-key lookup (ShazamIO + LRCLIB + Smith-Waterman)
│   ├── smart_mix.py              # Unlimited multi-song mashup & unsung-lyric auto-trimmer
│   ├── aligner.py                # Wav2Vec2 CTC 20ms forced aligner + Vietnamese singing Whisper
│   ├── verifier.py               # 6-check alignment quality gate (dual-track aware)
│   └── pipeline.py               # Unified orchestration & cached 0.4s re-alignment
├── static/                       # LyricSync Studio darkroom Web UI (vanilla HTML/CSS/JS)
├── tools/
│   ├── showcase_studio.py        # Showcase Video Studio FastAPI server + live preview API
│   ├── polish_showcase.py        # 4-style x 6+ theme audio-reactive renderer (CLI & module)
│   ├── gpu_compositor.py         # PyTorch CUDA GPU compositor (3D F.grid_sample, glow, blur)
│   ├── video_accel.py            # Multi-vendor HW detector (CUDA/NVENC/AMF/QSV/VideoToolbox/x264)
│   └── showcase_ui/              # Showcase Studio Web UI (live scrubber + 4s video preview)
├── assets/                       # Real rendered showcase preview screenshots
├── 0_Cai_Dat.bat                 # 1-click Windows installer (auto CUDA/CPU PyTorch)
├── 1_Chay_LyricSync.bat          # 1-click LyricSync Studio launcher
├── 2_Lam_Dep_Video_Showcase.bat  # 1-click Showcase Video Studio launcher
├── DESIGN.md                     # OKLCH design system specification
└── requirements.txt              # Python dependencies
```

---

## 🔍 What Actually Runs & Known Limits

| Area | Status | Notes / Boundaries |
| :--- | :---: | :--- |
| **Exact & Smart-Mix CTC 20ms Sync** | ✅ Verified | Runs 100% locally on GPU or CPU; first run downloads HuggingFace/Demucs weights automatically. |
| **Audio-Only Layer 1 & 1.5 Recovery** | ✅ Verified | Requires internet access for free `ShazamIO` / `LRCLIB` queries; falls back offline to Layer 2 ASR. |
| **Dual-Track Overlap (`\|\|`)** | ✅ Verified | Best accuracy when lyrics are provided or edited with `Line A \|\| Line B` syntax for dense overlaps. |
| **Showcase Studio GPU Acceleration** | ✅ Verified | Automatically probes real 1-frame encode; safely skips incompatible drivers (e.g., NVENC API mismatch) and falls back cleanly. |
| **Multi-Song Remix Heavily Pitch-Shifted** | ⚠️ Partial | Extreme nightcore/chipmunk pitch shifts (`> +4 semitones`) can lower Shazam hit rate; paste lyrics in Smart-Mix mode for best results. |

---

## 📄 License

Released under the [MIT License](LICENSE).
