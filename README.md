<div align="center">

# ToolLyrics — LyricSync Studio

**20ms Word-Level Lyric Forced Alignment · Unlimited Multi-Song Mashup Filter · Dual-Track Overlapping Vocals · Zero Cloud API Keys**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/Hardware-Auto%20GPU%20CUDA%20%2F%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Alignment Precision](https://img.shields.io/badge/Precision-Wav2Vec2%20CTC%2020ms-F59E0B)](#-verified-benchmarks)
[![Zero API Keys](https://img.shields.io/badge/API%20Keys-0%20Required%20(100%25%20Local)-10B981)](#-core-capabilities)
[![Demo Video](https://img.shields.io/badge/Demo-Watch%20on%20YouTube-FF0000?logo=youtube&logoColor=white)](https://youtu.be/pGL_P1N9M38)
[![License: MIT](https://img.shields.io/badge/License-MIT-6366F1)](LICENSE)

*Drop in any song, remix, or multi-track mashup (with or without lyrics) — get verified 20ms word-by-word timestamps (`word_sync.json` & enhanced `.lrc`) locally on your own hardware.*

[Demo Video](#-demo-video) · [Why ToolLyrics](#-why-toollyrics) · [Capabilities](#-core-capabilities) · [Architecture](#-system-architecture) · [Benchmarks](#-verified-benchmarks) · [Quick Start](#-quick-start)

</div>

---

## 🎬 Demo Video

<div align="center">
  <a href="https://youtu.be/pGL_P1N9M38" target="_blank" rel="noopener noreferrer">
    <img src="assets/lyricsync_ui.jpg" alt="Watch LyricSync Studio Demo on YouTube" width="880" />
  </a>
  <br /><br />
  <a href="https://youtu.be/pGL_P1N9M38" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/badge/%E2%96%B6%20Watch%20Full%20Demo%20on%20YouTube-youtu.be%2FpGL__P1N9M38-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Watch Full Demo on YouTube" />
  </a>
  <p><em>Live test: 20ms word-level CTC alignment, mashup lyric sync, interactive verification &amp; real-time playback.</em></p>
</div>

---

## ⚡ Why ToolLyrics?

Standard Whisper and auto-caption tools drift on singing vocals, hallucinate Vietnamese diacritics, break completely on DJ remixes/mashups, and collapse when two voices sing simultaneously. **LyricSync Studio** solves all of these locally with **zero paid API keys**:

| Capability | Typical Whisper / Auto-Caption Tools | **ToolLyrics (LyricSync Studio)** |
| :--- | :--- | :--- |
| **Word Timing Precision** | ~150–400ms segment drift | **20ms frame-level Wav2Vec2 CTC** on Demucs-isolated vocals |
| **Vietnamese Singing Accuracy** | High WER, frequent wrong tones | **3-Layer Zero-Key Recovery** (`ShazamIO` + `LRCLIB` + `vi-lyrics-large-v2-ct2`) |
| **Remix / Multi-Song Mashups** | Hallucinates or desyncs completely | **Smart-Mix Smith-Waterman filter** (unlimited songs, auto-cuts unsung verses) |
| **Overlapping Mashup Vocals** | Drops one voice or corrupts timestamps | **Dual-Track Overlap (`track: 1` & `track: 2`, `\|\|`)** with per-track monotonicity |
| **Quality Assurance** | Manual spot-checking only | **6-Check Automated Verification Gate** + **0.4s GPU live in-place editor** |
| **Hardware Scaling** | Manual flags or CPU-only | **Auto-detects NVIDIA CUDA GPU / multi-core CPU** out of the box |
| **Cost & Privacy** | Paid API keys / cloud uploads | **100% Free & Local** — runs directly on your machine |

---

## 🚀 Core Capabilities

### 1. Three-Mode Universal Sync Engine
- **Exact Lyrics Mode (Audio + Lyrics):** Isolates clean vocals via `Demucs` (`htdemucs`), runs frame-level **Wav2Vec2 CTC forced alignment (20ms stride)**, and locks every single word to the exact sung millisecond.
- **Smart Remix & Unlimited Multi-Song Mashup Mode (`core/smart_mix.py`):** Paste full lyrics from **any number of songs** (or load multiple `.txt` / `.lrc` files). The cross-song Smith-Waterman extractor automatically:
  - Cuts every unsung verse/chorus (**0 leaked words** in live 4-song tests),
  - Tracks rapid DJ switches (`Song A → Song B → Song A → Song B`, up to 40 transitions),
  - Preserves exact word order and timing across tempo shifts and spliced mashups.
- **Zero-API-Key Audio-Only Mode (Audio Only — No Lyrics Provided):**
  1. **Layer 1 (Exact Track Recovery):** `ShazamIO` audio fingerprint + `LRCLIB` duration-verified lookup (`<= 18s` delta).
  2. **Layer 1.5 (Mashup Recovery):** Staggered multi-window `ShazamIO` scanning + filename DJ-tag parsing + multi-song `LRCLIB` pool + iterative Smith-Waterman alignment + mid-line DJ splice trimming.
  3. **Layer 2 (Singing-Specialized ASR):** `kelvinbksoh/whisper-large-v2-vietnamese-lyrics-transcription` converted to **CTranslate2 FP16** with anti-hallucination decoding (`repetition_penalty=1.12`, `no_repeat_ngram_size=3`).

### 2. Dual-Track Overlapping Vocals (`||` & `[v2]`)
When a remix or mashup layers two vocal lines at the same time:
- **Auto-detects** overlapping residual words and rapid (`<= 5s`) ping-pong vocal interleaving.
- **Manual syntax** (`Main vocal line || Secondary overlapping vocal`) supported both on initial input and inside the live editor.
- **Per-track monotonic verification** (`track: 1` & `track: 2`), enhanced `[v2]` `.lrc` export, and simultaneous dual-lane live readout in the Web UI.

### 3. 6-Check Automated Verification Gate & 0.4s Live Editor
Before exporting, `core/verifier.py` runs **6 deterministic quality checks** (word coverage, per-track timestamp monotonicity, boundary sanity, word duration bounds, vocal energy ratio, and confidence distribution) and highlights any low-confidence word chips directly on screen:
- Click any word to audition its exact audio slice; double-click to edit a single word inline.
- Open **Edit Full Lyrics** to fix lines or add `||` overlaps and **re-align in ~0.4s on GPU** (reuses cached Demucs vocal stems without re-running separation).
- Includes interactive waveform scrubbing, playback speed (`0.5×`–`1.5×`), global millisecond offset slider, and 1-click export to `word_sync.json`, enhanced `.lrc`, or clipboard JSON.

### 4. Automatic Hardware Acceleration (`core/hardware.py`)
Automatically detects **NVIDIA CUDA GPU (FP16/BF16)** or falls back cleanly to optimized multi-core **CPU** execution — displaying live hardware status right in the studio top bar.

---

## 🏗 System Architecture

```mermaid
flowchart LR
    A["Audio / Remix / Mashup"] --> B["Demucs Vocal Isolation"]
    B --> C{"Lyrics Provided?"}
    C -- "Yes (Exact Song)" --> F["Wav2Vec2 CTC 20ms Aligner"]
    C -- "Yes (Remix / Multi-Song)" --> D["Smart-Mix Smith-Waterman Filter"]
    D --> F
    C -- "No (Audio-Only)" --> E["3-Layer Recovery: ShazamIO -> Multi-LRCLIB -> Vi-Lyrics Whisper CT2"]
    E --> F
    F --> G["Dual-Track Overlap Resolver (track 1 & 2)"]
    G --> H["6-Check Verification Gate + 0.4s GPU Live Re-Align"]
    H --> I["word_sync.json / Enhanced .lrc"]
```

---

## 📊 Verified Benchmarks

All accuracy and speed figures below were measured directly on real Vietnamese tracks and mashups using an **NVIDIA RTX 4060 Laptop GPU (8 GB VRAM)**:

| Test Scenario | Mode | Measured Result |
| :--- | :--- | :--- |
| **57s Vietnamese SoundCloud Mashup** | Audio-Only (0 API keys) | **100.00% word accuracy** (`0.00% WER`, `127/127` words) |
| **25s Rap Mashup (`Track 06 × Nơi Này Có Anh ATOM`)** | Audio-Only (0 API keys) | **100% exact** on all `95/95` rap words |
| **4-Song Mashup Input (~1,400 words, 2 unsung songs)** | Smart-Mix Filter | **0 leaked words** — exact `127/127` sung words extracted |
| **Rapid `A → B → A → B` 3-in-1 Mashup** | Smart-Mix + Dual-Track | **100% coverage**, clean dual-track overlap alignment |
| **4-Song Vietnamese Singing Corpus (ASR Layer 2)** | `vi-lyrics-large-v2-ct2` | Average WER reduced from **`27.6% → 19.3%`** |
| **Full Song Exact Sync (`Tìm Lại Bầu Trời`)** | Audio-Only Layer 1 + CTC | **Verification PASS `100/100`** |
| **In-Place Lyric Edit & Re-Align** | Cached Demucs + GPU CTC | **`~0.4s – 2.0s`** end-to-end |

---

## ⚙️ Quick Start

### Prerequisites
- **Python 3.10+** and **FFmpeg** available in `PATH`
- Optional: **NVIDIA GPU (CUDA)** for fast GPU alignment (multi-core CPU works automatically out of the box)

### 1. One-Click Install (Windows)
Double-click **`0_Cai_Dat.bat`** — creates `.venv`, detects NVIDIA GPU to install CUDA PyTorch (or CPU PyTorch otherwise), and installs all dependencies from `requirements.txt`.

Or install manually on **Windows / macOS / Linux**:
```bash
git clone https://github.com/tuananh810-fake/ToolLyrics.git
cd ToolLyrics
python -m venv .venv
# Activate .venv, then install PyTorch (CUDA or CPU) + dependencies:
pip install torch torchaudio
pip install -r requirements.txt
```

### 2. Launch Web Studio
Double-click **`1_Chay_LyricSync.bat`** or run:
```bash
python app.py
```
Opens automatically at `http://127.0.0.1:8088`.

### 3. CLI Usage
```bash
# Sync with provided lyrics (.txt or .lrc)
python app.py --cli "song.mp3" --lyrics "song.lrc"

# Audio-only mode (3-layer zero-API-key recovery + 20ms CTC forced alignment)
python app.py --cli "mashup.mp3"
```

---

## 📦 Output Formats (`word_sync.json` & Enhanced `.lrc`)

<details>
<summary>Inspect <code>word_sync.json</code> and dual-track <code>[v2]</code> LRC output</summary>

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

Enhanced `.lrc` output embeds per-word timestamps (`<mm:ss.xx>`) and prefixes secondary overlapping lines with `[v2]` for karaoke players and NLE/subtitle pipelines.

</details>

---

## 🧭 Project Structure

```text
ToolLyrics/
├── app.py                   # FastAPI web studio server & CLI (--cli)
├── core/
│   ├── hardware.py          # Automatic NVIDIA CUDA GPU / CPU detection
│   ├── audio.py             # FFmpeg decoding & Demucs vocal separation
│   ├── lyric_lookup.py      # 3-layer zero-API-key recovery (ShazamIO + LRCLIB + Smith-Waterman)
│   ├── smart_mix.py         # Unlimited multi-song mashup filter & unsung-lyric auto-trimmer
│   ├── aligner.py           # Wav2Vec2 CTC 20ms forced aligner + Vietnamese singing Whisper CT2
│   ├── verifier.py          # 6-check alignment verification gate (dual-track aware)
│   └── pipeline.py          # Unified pipeline orchestration & cached 0.4s re-alignment
├── static/                  # Darkroom Web UI (vanilla HTML/CSS/JS, OKLCH design tokens)
├── assets/                  # Real interface preview screenshot
├── 0_Cai_Dat.bat            # 1-click Windows environment installer (auto CUDA/CPU)
├── 1_Chay_LyricSync.bat     # 1-click Web Studio launcher
├── DESIGN.md                # OKLCH design token specification
└── requirements.txt         # Python dependencies
```

---

## 🔍 What Actually Runs & Known Limits

| Area | Status | Notes / Boundaries |
| :--- | :---: | :--- |
| **Exact & Smart-Mix CTC 20ms Sync** | ✅ Verified | Runs 100% locally on GPU or CPU; first run caches HuggingFace/Demucs weights automatically. |
| **Audio-Only Layer 1 & 1.5 Recovery** | ✅ Verified | Uses free `ShazamIO` / `LRCLIB` lookups (0 API keys); falls back offline to Layer 2 singing ASR. |
| **Dual-Track Overlap (`\|\|`)** | ✅ Verified | Best precision when dense overlaps are provided or refined with `Line A \|\| Line B` in the live editor. |
| **Heavily Pitch-Shifted Nightcore** | ⚠️ Partial | Extreme pitch shifts (`> +4 semitones`) can lower Shazam hit rate; paste lyrics in Smart-Mix mode for best accuracy. |

---

## 📄 License

Released under the [MIT License](LICENSE).
