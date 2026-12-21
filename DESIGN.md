# DESIGN.md — LyricSync Studio

## 1. Discovery Context
- **Artifact Type:** Focused Pro Audio Utility Web App (Vietnamese Word-Level Lyric Sync & Verification Tool)
- **Audience & Primary Outcome:** Creators and AI pipelines dropping a music file (+ optional lyric text/file) to get a verified word-level timestamp file (`word_sync.json`) in minimal clicks.
- **Positioning:** Technical / Studio Mastering Utility (calm, precise, zero marketing fluff).
- **Brand Adjectives:** Precision, Tactile, Uncluttered, Studio-Grade, Calm.
- **3-Word Essence:** *Swiss Mastering Console*

## 2. Aesthetic Commitment & Signature Move
- **Aesthetic:** OKLCH Single-Accent Studio Dark Minimal (designed dark mode with lightness-stepped surfaces, avoiding purple/indigo AI gradients, neon glow, or glassmorphism).
- **Signature Move:** **Precision Mastering Rail + Gated Verification Stage** — an asymmetric 2-zone workstation (left 380px fixed input rail containing strictly the 2 inputs + hardware telemetry pill + single primary CTA; right fluid verification stage combining a tactile waveform scrubber, 6-check automated QA gate, live word-level sync ribbon with inline double-click correction, and gated output download).

## 3. Typography System
- **Display:** `"Be Vietnam Pro"`, sans-serif (weights 600–700, native Vietnamese diacritic geometry)
- **Body:** `"Plus Jakarta Sans"`, sans-serif (weights 400–600)
- **Monospace / Figures:** `"JetBrains Mono"`, ui-monospace, monospace (`font-variant-numeric: tabular-nums`)
- **Scale Ratio:** `1.2` (Minor Third — deliberate functional utility density; base `15px`):
  - `--text-xs: 12px` (captions / timestamps)
  - `--text-sm: 13.5px` (labels / badges)
  - `--text-base: 15px` (body / buttons)
  - `--text-lg: 18px` (section titles)
  - `--text-xl: 22px` (app wordmark / active line)
  - `--text-display: 40px` (active word readout)

## 4. Color System (OKLCH, 60-30-10)
| Token | Value | Role |
|---|---|---|
| `--bg` | `oklch(0.145 0.008 245)` | Canvas background (near-black slate, not `#000`) |
| `--surface` | `oklch(0.185 0.008 245)` | Primary panel surface |
| `--surface-2` | `oklch(0.225 0.009 245)` | Elevated control / hover surface |
| `--fg` | `oklch(0.955 0.004 245)` | Primary off-white text |
| `--muted` | `oklch(0.67 0.010 245)` | Secondary labels & metadata |
| `--border` | `oklch(0.275 0.009 245)` | Crisp 1px structural dividers |
| `--border-strong` | `oklch(0.36 0.012 245)` | Focus / active hairline |
| `--accent` | `oklch(0.73 0.16 48)` | Studio Copper (primary CTA, playhead, active word) |
| `--accent-fg` | `oklch(0.15 0.015 48)` | High-contrast dark ink on solid copper |
| `--pass` | `oklch(0.73 0.14 155)` | Verification PASS state |
| `--warn` | `oklch(0.81 0.14 82)` | Verification WARN / low-confidence flag |
| `--fail` | `oklch(0.66 0.17 22)` | Verification FAIL / error |

## 5. Spacing, Radius, Elevation & Motion
- **Spacing Unit:** `4px` base (`8px` tight intra-group, `16px` control gap, `24px` section separation).
- **Radii (max 2):** `--radius-sm: 6px`, `--radius-md: 10px` (pills `999px` strictly for compact status badges).
- **Elevation:** Lightness steps + `1px solid var(--border)` only (no diffuse drop shadows stacked on hairline borders, no colored glows).
- **Motion:** `--dur-fast: 140ms`, `--dur-normal: 220ms`, `--ease-out: cubic-bezier(0.23, 1, 0.32, 1)`; animate `transform` and `opacity` only; `prefers-reduced-motion` swaps motion for instant opacity.
- **Iconography:** Custom inline SVG set (`24×24`, `stroke-width="1.75"`, round caps/joins, zero emoji UI icons).

## 6. Accessibility & Slop-Audit Record
- **WCAG 2.2 AA:** Contrast `>= 4.5:1` across all text/surface pairs; visible `box-shadow` focus ring; keyboard shortcuts (`Space` play/pause, arrow keys seek, `Enter` edit); `>= 36px` interactive targets; non-drag file picker fallback; verification states paired with explicit text (`ĐẠT` / `CẦN KIỂM TRA` / `LỖI`) + icon (never color alone).
- **Slop Audit:** Verified clean against `slop-checklist.md` (no purple/indigo gradient, no Inter/Roboto/Space Grotesk, no nested cards, no glassmorphism, no glowing shadows, no hero bloat, 0px overflow on 1280×800 and 375×812).
