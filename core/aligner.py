#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Căn chỉnh lời từng từ 20ms CTC (hỗ trợ cả chế độ có lời lẫn chỉ cần file nhạc)."""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .audio import compute_rms_envelope, read_wav_float32
from .hardware import HardwareProfile, detect_hardware

CTC_MODELS = {
    "vi": "nguyenvulebinh/lyric-alignment",
    "mms": "MahmoudAshraf/mms-300m-1130-forced-aligner",
}

DIGIT_TO_VI = {
    "0": "không", "1": "một", "2": "hai", "3": "ba", "4": "bốn",
    "5": "năm", "6": "sáu", "7": "bảy", "8": "tám", "9": "chín",
}


def strip_vietnamese(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    no_mark = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9']", "", no_mark.lower())


def clean_display_word(word: str) -> str:
    w = word.strip()
    w = re.sub(r'^[\s"\'“”‘’(\[{.,!?;:…\-–—]+', "", w)
    w = re.sub(r'[\s"\'“”‘’)\]}.,!?;:…\-–—]+$', "", w)
    return w.strip()


def expand_digits_vi(word: str) -> str:
    if not any(ch.isdigit() for ch in word):
        return word
    return "".join(DIGIT_TO_VI.get(ch, ch) for ch in word)


_SECTION_HEADER_RE = re.compile(
    r"^(?:đk|dk|điệp\s*khúc|chorus|pre[\s-]*chorus|verse\s*\d*|bridge|intro|outro|rap|hook|ver\s*\d*|x\d+)\s*[:.\-–—]*$",
    flags=re.IGNORECASE,
)


def parse_lyrics_lines(lyrics_text: str) -> List[Dict[str, Any]]:
    """
    Tách lời bài hát (.txt hoặc .lrc) thành danh sách từ sạch, bỏ thẻ metadata, nhãn 'ĐK/Chorus' & mốc thời gian.
    Hỗ trợ cú pháp chồng lời `Câu lớp 1 || Câu lớp 2`: tự gán `track=1` và `track=2` cùng `overlap_pair`.
    """
    words: List[Dict[str, Any]] = []
    idx = 0
    line_no = 0
    pair_id = 0
    for raw_ln in lyrics_text.splitlines():
        ln = raw_ln.strip()
        if not ln or re.fullmatch(r"\[[^\]]{1,80}\]", ln):
            continue
        ln = re.sub(r"[\[<]\d{1,3}:\d{2}(?:[.,]\d{1,3})?[\]>]", " ", ln).strip()
        if not ln or _SECTION_HEADER_RE.match(ln):
            continue

        if "||" in ln:
            parts = [p.strip() for p in ln.split("||") if p.strip()]
            if len(parts) >= 2:
                pair_id += 1
                for tr_idx, part_txt in enumerate(parts[:2], start=1):
                    toks = [clean_display_word(tok) for tok in part_txt.split()]
                    toks = [t for t in toks if t]
                    if not toks:
                        continue
                    line_no += 1
                    for txt in toks:
                        idx += 1
                        words.append({
                            "id": idx,
                            "line": line_no,
                            "text": txt,
                            "track": tr_idx,
                            "overlap_pair": pair_id,
                        })
                continue

        toks = [clean_display_word(tok) for tok in ln.split()]
        toks = [t for t in toks if t]
        if not toks:
            continue
        line_no += 1
        for txt in toks:
            idx += 1
            words.append({"id": idx, "line": line_no, "text": txt, "track": 1})
    return words


def _load_ctc_model(model_id: str):
    """Nạp đúng kiến trúc nguyenvulebinh/lyric-alignment (3 tầng feature_transform trước lm_head)."""
    from collections import OrderedDict
    from torch import nn
    from transformers import AutoModelForCTC, Wav2Vec2Model, Wav2Vec2PreTrainedModel
    from transformers.modeling_outputs import CausalLMOutput

    if model_id == CTC_MODELS["vi"] or "lyric-alignment" in model_id:
        class _LyricAlignmentWav2Vec2ForCTC(Wav2Vec2PreTrainedModel):
            def __init__(self, config):
                super().__init__(config)
                self.wav2vec2 = Wav2Vec2Model(config)
                self.dropout = nn.Dropout(config.final_dropout)
                self.feature_transform = nn.Sequential(OrderedDict([
                    ("linear1", nn.Linear(config.hidden_size, config.hidden_size)),
                    ("bn1", nn.BatchNorm1d(config.hidden_size)),
                    ("activation1", nn.LeakyReLU()),
                    ("drop1", nn.Dropout(config.final_dropout)),
                    ("linear2", nn.Linear(config.hidden_size, config.hidden_size)),
                    ("bn2", nn.BatchNorm1d(config.hidden_size)),
                    ("activation2", nn.LeakyReLU()),
                    ("drop2", nn.Dropout(config.final_dropout)),
                    ("linear3", nn.Linear(config.hidden_size, config.hidden_size)),
                    ("bn3", nn.BatchNorm1d(config.hidden_size)),
                    ("activation3", nn.LeakyReLU()),
                    ("drop3", nn.Dropout(config.final_dropout)),
                ]))
                self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
                self.post_init()

            def forward(self, input_values, attention_mask=None):
                outputs = self.wav2vec2(input_values, attention_mask=attention_mask)
                h = self.dropout(outputs[0])
                b, t, f = h.size()
                h = self.feature_transform(h.reshape(b * t, f)).view(b, t, f)
                return CausalLMOutput(logits=self.lm_head(h))

        return _LyricAlignmentWav2Vec2ForCTC.from_pretrained(model_id)

    return AutoModelForCTC.from_pretrained(model_id)


class CTCForcedAligner:
    """Bộ căn chỉnh cưỡng bức CTC 20ms tăng tốc tự động trên GPU CUDA hoặc CPU."""

    _MODEL_CACHE: Dict[Tuple[str, str], Tuple[Any, Any]] = {}

    def __init__(
        self,
        model_key: str = "vi",
        hw: Optional[HardwareProfile] = None,
        log_cb: Callable[[str], None] = print,
    ) -> None:
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.hw = hw or detect_hardware()
        self.device = self.hw.device
        self.model_id = CTC_MODELS.get(model_key, model_key)

        cache_key = (self.model_id, self.device)
        if cache_key in self._MODEL_CACHE:
            self.tokenizer, self.model = self._MODEL_CACHE[cache_key]
        else:
            log_cb(f"Đang nạp model CTC '{self.model_id}' trên {self.hw.device_label}...")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                self.model = _load_ctc_model(self.model_id).to(self.device).eval()
            except Exception as exc:
                if self.model_id != CTC_MODELS["mms"]:
                    log_cb(f"Không nạp được {self.model_id} ({exc}), chuyển sang MMS-300M...")
                    self.model_id = CTC_MODELS["mms"]
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                    self.model = _load_ctc_model(self.model_id).to(self.device).eval()
                else:
                    raise
            self._MODEL_CACHE[(self.model_id, self.device)] = (self.tokenizer, self.model)

        self.vocab: Dict[str, int] = self.tokenizer.get_vocab()
        blank = getattr(self.model.config, "pad_token_id", None)
        if blank is None:
            blank = getattr(self.tokenizer, "pad_token_id", None)
        self.blank_id: int = int(blank) if blank is not None else 0
        self.supports_vi_accents: bool = ("á" in self.vocab or "đ" in self.vocab or "ơ" in self.vocab)

    def compute_emissions(self, samples: np.ndarray, sr: int = 16000, chunk_sec: float = 30.0, pad_sec: float = 2.0) -> Tuple[np.ndarray, float]:
        torch = self.torch
        if len(samples) < 1600:
            samples = np.pad(samples, (0, 1600 - len(samples)), mode="constant")

        total_samples = len(samples)
        duration = total_samples / float(sr)
        chunk_len = int(chunk_sec * sr)
        pad_len = int(pad_sec * sr)
        chunks_out: List[np.ndarray] = []

        with torch.no_grad():
            pos = 0
            while pos < total_samples:
                end = min(total_samples, pos + chunk_len)
                w_start = max(0, pos - pad_len)
                w_end = min(total_samples, end + pad_len)
                seg = samples[w_start:w_end].astype(np.float32)
                std = float(np.std(seg))
                if std > 1e-6:
                    seg = (seg - float(np.mean(seg))) / std

                inp = torch.from_numpy(seg).unsqueeze(0).to(self.device)
                if self.device == "cuda" and self.hw.ctc_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = self.model(inp).logits[0]
                else:
                    logits = self.model(inp).logits[0]

                lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
                n_frames = lp.shape[0]
                seg_len = max(1, w_end - w_start)
                left_cut = int(round((pos - w_start) / float(seg_len) * n_frames))
                right_cut = max(left_cut + 1, min(n_frames, int(round((end - w_start) / float(seg_len) * n_frames))))
                chunks_out.append(lp[left_cut:right_cut])
                pos = end

        emissions = np.concatenate(chunks_out, axis=0)
        return emissions, duration / float(max(1, emissions.shape[0]))

    def _word_to_token_ids(self, word_text: str) -> List[int]:
        spoken = expand_digits_vi(word_text)
        ids: List[int] = []
        if self.supports_vi_accents:
            for ch in spoken.lower():
                if ch in self.vocab and self.vocab[ch] != self.blank_id:
                    ids.append(self.vocab[ch])
                else:
                    for fc in strip_vietnamese(ch):
                        if fc in self.vocab and self.vocab[fc] != self.blank_id:
                            ids.append(self.vocab[fc])
        else:
            for ch in strip_vietnamese(spoken):
                if ch in self.vocab and self.vocab[ch] != self.blank_id:
                    ids.append(self.vocab[ch])
        return ids

    def align_words(
        self,
        samples: np.ndarray,
        words: List[Dict[str, Any]],
        sr: int = 16000,
        time_offset: float = 0.0,
        precomputed_emissions: Optional[Tuple[np.ndarray, float]] = None,
    ) -> List[Dict[str, Any]]:
        if not words:
            return []
        duration = len(samples) / float(sr)
        if precomputed_emissions is not None:
            emissions, sec_per_frame = precomputed_emissions
        else:
            emissions, sec_per_frame = self.compute_emissions(samples, sr=sr)
        T = emissions.shape[0]

        tokens: List[int] = []
        token_word_idx: List[int] = []
        for w_idx, w in enumerate(words):
            for tid in self._word_to_token_ids(w["text"]):
                tokens.append(tid)
                token_word_idx.append(w_idx)

        N = len(tokens)
        min_frames = N + sum(1 for i in range(1, N) if tokens[i] == tokens[i - 1])
        if N == 0 or T < max(2, min_frames):
            step = duration / float(max(1, len(words)))
            return [
                {**w, "start": round(time_offset + i * step, 3), "end": round(time_offset + (i + 0.9) * step, 3), "confidence": 0.2}
                for i, w in enumerate(words)
            ]

        L = 2 * N + 1
        S = np.full(L, self.blank_id, dtype=np.int32)
        S[1::2] = np.array(tokens, dtype=np.int32)

        allow_skip = np.zeros(L, dtype=bool)
        for s_idx in range(2, L):
            if S[s_idx] != self.blank_id and S[s_idx] != S[s_idx - 2]:
                allow_skip[s_idx] = True

        neg_inf = np.float32(-1e9)
        prev = np.full(L, neg_inf, dtype=np.float32)
        prev[0] = emissions[0, S[0]]
        if L > 1:
            prev[1] = emissions[0, S[1]]

        bp = np.zeros((T, L), dtype=np.int8)
        c1 = np.empty(L, dtype=np.float32)
        c2 = np.empty(L, dtype=np.float32)

        for t in range(1, T):
            c0 = prev
            c1[0] = neg_inf
            c1[1:] = prev[:-1]
            c2[:2] = neg_inf
            c2[2:] = np.where(allow_skip[2:], prev[:-2], neg_inf)

            best = c0.copy()
            mv = np.zeros(L, dtype=np.int8)
            m1 = c1 > best
            best[m1] = c1[m1]
            mv[m1] = 1
            m2 = c2 > best
            best[m2] = c2[m2]
            mv[m2] = 2

            bp[t] = mv
            prev = best + emissions[t, S]

        path = np.zeros(T, dtype=np.int32)
        cur_s = (L - 1) if (L == 1 or prev[L - 1] >= prev[L - 2]) else (L - 2)
        for t in range(T - 1, -1, -1):
            path[t] = cur_s
            if t > 0:
                cur_s = max(0, cur_s - int(bp[t, cur_s]))

        word_frames: List[List[int]] = [[] for _ in range(len(words))]
        word_logps: List[List[float]] = [[] for _ in range(len(words))]
        for t in range(T):
            st = int(path[t])
            if st % 2 == 1:
                w_idx = token_word_idx[(st - 1) // 2]
                word_frames[w_idx].append(t)
                word_logps[w_idx].append(float(emissions[t, S[st]]))

        aligned: List[Dict[str, Any]] = []
        for i, w in enumerate(words):
            frames = word_frames[i]
            if frames:
                s_t = time_offset + frames[0] * sec_per_frame
                e_t = time_offset + (frames[-1] + 1) * sec_per_frame
                conf = float(np.clip(math.exp(float(np.mean(word_logps[i]))), 0.0, 1.0))
                aligned.append({**w, "start": round(s_t, 3), "end": round(max(s_t + 0.04, e_t), 3), "confidence": round(conf, 3)})
            else:
                prev_e = aligned[-1]["end"] if aligned else time_offset
                aligned.append({**w, "start": round(prev_e, 3), "end": round(prev_e + 0.12, 3), "confidence": 0.1})
        return aligned


VI_LYRICS_HF_REPO = "kelvinbksoh/whisper-large-v2-vietnamese-lyrics-transcription"
VI_LYRICS_CT2_DIR = Path.home() / ".cache" / "lyricsync" / "vi-lyrics-large-v2-ct2"


def _resolve_vi_lyrics_model(
    hw: HardwareProfile,
    log_cb: Callable[[str], None] = print,
) -> Tuple[str, str]:
    """
    Ưu tiên model chuyên hát tiếng Việt `vi-lyrics-large-v2-ct2` (WER 19.3% vs 27.6% của medium)
    khi máy có GPU >= 6GB VRAM. Tự động chuyển đổi sang CTranslate2 1 lần duy nhất nếu chưa có cache.
    """
    if (VI_LYRICS_CT2_DIR / "model.bin").exists():
        return str(VI_LYRICS_CT2_DIR), "vi-lyrics-large-v2-ct2"

    if hw.cuda_available and (hw.gpu_vram_gb or 0) >= 6.0:
        try:
            import ctranslate2

            log_cb("Lần đầu nâng cấp: đang tải & tối ưu model chuyên lời hát tiếng Việt (CTranslate2 FP16)...")
            VI_LYRICS_CT2_DIR.parent.mkdir(parents=True, exist_ok=True)
            conv = ctranslate2.converters.TransformersConverter(
                VI_LYRICS_HF_REPO,
                copy_files=["tokenizer.json", "preprocessor_config.json"],
            )
            conv.convert(str(VI_LYRICS_CT2_DIR), quantization="float16", force=True)
            if (VI_LYRICS_CT2_DIR / "model.bin").exists():
                return str(VI_LYRICS_CT2_DIR), "vi-lyrics-large-v2-ct2"
        except Exception as exc:
            log_cb(f"Không nạp được model chuyên hát ({exc}) — dùng Whisper '{hw.whisper_default_model}'.")

    return hw.whisper_default_model, hw.whisper_default_model


def _split_words_into_lines(seg_words: List[Dict[str, Any]], start_line_no: int) -> List[Dict[str, Any]]:
    """Tách đoạn dài của Whisper thành từng câu hát gọn (dựa theo khoảng lặng >= 0.40s hoặc viết hoa đầu câu)."""
    if not seg_words:
        return []
    groups: List[List[Dict[str, Any]]] = [[seg_words[0]]]
    for w in seg_words[1:]:
        prev = groups[-1][-1]
        gap = float(w["start"]) - float(prev["end"])
        cur_len = len(groups[-1])
        is_cap_start = bool(w["text"]) and w["text"][0].isupper() and cur_len >= 3
        if gap >= 0.42 or is_cap_start or cur_len >= 14:
            groups.append([w])
        else:
            groups[-1].append(w)

    out_segs: List[Dict[str, Any]] = []
    ln_no = start_line_no
    for grp in groups:
        ln_no += 1
        for gw in grp:
            gw["line"] = ln_no
        out_segs.append({
            "line": ln_no,
            "start": float(grp[0]["start"]),
            "end": float(grp[-1]["end"]),
            "words": grp,
        })
    return out_segs


def transcribe_audio_only(
    wav_path: Path,
    hw: Optional[HardwareProfile] = None,
    language: str = "vi",
    model_size: Optional[str] = None,
    log_cb: Callable[[str], None] = print,
) -> Tuple[List[Dict[str, Any]], str]:
    """Chế độ chỉ cần file nhạc: Faster-Whisper (ưu tiên vi-lyrics-large-v2-ct2 cho tiếng Việt trên GPU)."""
    from faster_whisper import WhisperModel

    hw = hw or detect_hardware()
    if model_size:
        model_path, model_label = model_size, model_size
    elif language == "vi":
        model_path, model_label = _resolve_vi_lyrics_model(hw, log_cb=log_cb)
    else:
        model_path, model_label = hw.whisper_default_model, hw.whisper_default_model

    log_cb(f"Đang nghe lời tự động ('{model_label}' trên {hw.device_label})...")

    try:
        model = WhisperModel(
            model_path,
            device=hw.device,
            compute_type=hw.whisper_compute,
            cpu_threads=hw.cpu_threads,
        )
    except Exception:
        model_label = "small"
        model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=hw.cpu_threads)

    audio_samples, sr_w, wav_dur = read_wav_float32(wav_path)
    lang_arg = None if language == "auto" else language

    _HALLUCINATION_MARKERS = (
        "subscribe cho kênh", "ghiền mì gõ", "đăng ký kênh",
        "theo dõi kênh", "hãy subscribe", "cảm ơn các bạn đã theo dõi",
    )

    def _detect_vocal_rms_regions() -> Tuple[Optional[List[Tuple[float, float]]], Optional[np.ndarray], float, float]:
        """
        Tách các vùng có giọng hát thật dựa theo năng lượng Vocal-RMS (thay cho Silero Speech VAD
        vốn huấn luyện cho hội thoại nói và hay cắt mất các câu ngân dài ballad/cao trào).
        Trả về None nếu file chưa tách giọng sạch (nền nhạc dày).
        """
        if len(audio_samples) < sr_w:
            return None, None, 0.01, 0.0
        rms, hop = compute_rms_envelope(audio_samples, sr=sr_w, hop_ms=10)
        if len(rms) < 20:
            return None, None, hop, 0.0
        p95 = float(np.percentile(rms, 95))
        p10 = float(np.percentile(rms, 10))
        # Chỉ bật Vocal-RMS segmentation khi giọng đã sạch nền (Demucs vocals): p10 thấp so với p95
        if p95 < 1e-4 or (p10 / p95) > 0.25:
            return None, rms, hop, 0.0
        thresh = max(p10 * 2.0, p95 * 0.055)
        active = rms >= thresh
        raw_regs: List[List[float]] = []
        in_reg = False
        s_i = 0
        for idx_r, is_a in enumerate(active):
            if is_a and not in_reg:
                in_reg = True
                s_i = idx_r
            elif not is_a and in_reg:
                in_reg = False
                raw_regs.append([s_i * hop, idx_r * hop])
        if in_reg:
            raw_regs.append([s_i * hop, len(active) * hop])

        merged: List[List[float]] = []
        for rs, re_ in raw_regs:
            if re_ - rs < 0.15:
                continue
            if merged and rs - merged[-1][1] < 1.5:
                merged[-1][1] = re_
            else:
                merged.append([rs, re_])

        padded = [
            (max(0.0, rs - 0.35), min(wav_dur, re_ + 0.35))
            for rs, re_ in merged
            if (re_ - rs) >= 0.30
        ]
        return (padded if padded else None), rms, hop, thresh

    def _collect_segments(
        segments_gen: Any,
        time_offset: float,
        w_id_start: int,
        ln_no_start: int,
        rms_env: Optional[np.ndarray] = None,
        rms_hop: float = 0.01,
        rms_thresh: float = 0.0,
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        segs_out: List[Dict[str, Any]] = []
        w_id = w_id_start
        ln_no = ln_no_start
        for seg in segments_gen:
            low_txt = (seg.text or "").lower()
            if any(mk in low_txt for mk in _HALLUCINATION_MARKERS):
                continue
            seg_words: List[Dict[str, Any]] = []
            raw_words = getattr(seg, "words", None) or []
            if raw_words:
                for w in raw_words:
                    txt = clean_display_word(w.word)
                    if not txt:
                        continue
                    ws = round(time_offset + float(w.start), 3)
                    we = round(time_offset + float(w.end), 3)
                    if rms_env is not None and rms_thresh > 0.0:
                        i0 = max(0, min(len(rms_env) - 1, int(ws / rms_hop)))
                        i1 = max(i0 + 1, min(len(rms_env), int(we / rms_hop) + 1))
                        if float(np.max(rms_env[i0:i1])) < rms_thresh * 0.65:
                            continue
                    w_id += 1
                    seg_words.append({
                        "id": w_id,
                        "text": txt,
                        "start": ws,
                        "end": we,
                        "confidence": round(float(getattr(w, "probability", 0.6) or 0.6), 3),
                    })
            else:
                toks = [clean_display_word(t) for t in seg.text.split()]
                toks = [t for t in toks if t]
                if toks:
                    span = max(0.2, float(seg.end) - float(seg.start))
                    step = span / len(toks)
                    for k, t in enumerate(toks):
                        ws = round(time_offset + float(seg.start) + k * step, 3)
                        we = round(time_offset + float(seg.start) + (k + 0.9) * step, 3)
                        w_id += 1
                        seg_words.append({
                            "id": w_id,
                            "text": t,
                            "start": ws,
                            "end": we,
                            "confidence": 0.5,
                        })
            if seg_words:
                split_segs = _split_words_into_lines(seg_words, start_line_no=ln_no)
                if split_segs:
                    ln_no = split_segs[-1]["line"]
                    segs_out.extend(split_segs)
        return segs_out, w_id, ln_no

    def _run_whisper(use_vad: bool) -> Tuple[List[Dict[str, Any]], str]:
        segments_gen, info = model.transcribe(
            audio_samples,
            language=lang_arg,
            word_timestamps=True,
            vad_filter=use_vad,
            vad_parameters={"threshold": 0.22, "min_silence_duration_ms": 500} if use_vad else None,
            condition_on_previous_text=False,
            no_speech_threshold=0.55,
            log_prob_threshold=-0.95,
            compression_ratio_threshold=2.2,
            repetition_penalty=1.12,
            no_repeat_ngram_size=3,
            beam_size=5,
        )
        segs_out, _, _ = _collect_segments(segments_gen, 0.0, 0, 0)
        return segs_out, getattr(info, "language", language)

    # Ưu tiên tách vùng hát theo Vocal-RMS (không dùng Silero Speech VAD để tránh cắt mất đoạn ngân ballad!)
    rms_regions, rms_env, rms_hop, rms_thresh = _detect_vocal_rms_regions()
    segments_out: List[Dict[str, Any]] = []
    detected_lang = language
    if rms_regions:
        w_cursor = 0
        ln_cursor = 0
        for rs, re_ in rms_regions:
            clip = audio_samples[int(rs * sr_w) : int(re_ * sr_w)]
            if len(clip) < int(0.25 * sr_w):
                continue
            segs_gen, info = model.transcribe(
                clip,
                language=lang_arg,
                word_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.55,
                log_prob_threshold=-0.95,
                compression_ratio_threshold=2.2,
                repetition_penalty=1.12,
                no_repeat_ngram_size=3,
                beam_size=5,
            )
            detected_lang = getattr(info, "language", detected_lang)
            part_segs, w_cursor, ln_cursor = _collect_segments(
                segs_gen, rs, w_cursor, ln_cursor,
                rms_env=rms_env, rms_hop=rms_hop, rms_thresh=rms_thresh,
            )
            segments_out.extend(part_segs)

    if not segments_out:
        segments_out, detected_lang = _run_whisper(use_vad=True)
    if not segments_out:
        log_cb("VAD lọc hết đoạn hát — chạy lại không dùng VAD...")
        segments_out, detected_lang = _run_whisper(use_vad=False)

    total_w = sum(len(s["words"]) for s in segments_out)
    log_cb(f"Đã nghe xong {len(segments_out)} câu ({total_w} từ, ngôn ngữ: {detected_lang}).")
    return segments_out, model_label


def calibrate_singing_timestamps(
    words: List[Dict[str, Any]],
    vocal_samples: np.ndarray,
    sr: int = 16000,
    lead_offset_ms: float = -30.0,
) -> List[Dict[str, Any]]:
    """Cắt khoảng lặng đầu từ theo năng lượng RMS giọng hát + gắn trường vocal_rms & chống chồng lấn."""
    if not words:
        return []
    duration = len(vocal_samples) / float(sr)
    rms, hop_sec = compute_rms_envelope(vocal_samples, sr=sr, hop_ms=10)
    p95 = float(np.percentile(rms, 95)) if len(rms) else 1.0
    rms_norm = np.clip(rms / max(p95, 1e-5), 0.0, 1.0)
    noise_floor = float(np.percentile(rms, 15)) if len(rms) else 0.0
    lead_sec = lead_offset_ms / 1000.0

    calibrated: List[Dict[str, Any]] = []
    for w in words:
        s = max(0.0, float(w["start"]))
        e = min(duration, max(s + 0.05, float(w["end"])))

        if len(rms) > 5 and (e - s) > 0.25:
            i0 = max(0, min(len(rms) - 1, int(s / hop_sec)))
            i1 = max(i0 + 1, min(len(rms), int(e / hop_sec) + 1))
            seg_rms = rms[i0:i1]
            peak = float(np.max(seg_rms)) if len(seg_rms) else 0.0
            thresh = max(noise_floor * 2.2, peak * 0.14)
            active = np.where(seg_rms >= thresh)[0]
            if len(active) > 0 and active[0] > 0:
                new_s = (i0 + int(active[0])) * hop_sec
                if (e - new_s) >= 0.08:
                    s = new_s

        s = max(0.0, s + lead_sec)
        e = min(duration, max(s + 0.05, e + lead_sec * 0.5))

        i0 = max(0, min(len(rms_norm) - 1, int(s / hop_sec)))
        i1 = max(i0 + 1, min(len(rms_norm), int(e / hop_sec) + 1))
        vocal_rms = round(float(np.mean(rms_norm[i0:i1])), 3) if len(rms_norm) else 0.0

        item: Dict[str, Any] = {
            "id": int(w.get("id", len(calibrated) + 1)),
            "line": int(w.get("line", 1)),
            "track": int(w.get("track", 1)),
            "text": str(w["text"]),
            "start": round(s, 3),
            "end": round(e, 3),
            "confidence": round(float(w.get("confidence", 0.5)), 3),
            "vocal_rms": vocal_rms,
        }
        if w.get("source"):
            item["source"] = str(w["source"])
        calibrated.append(item)

    # Chống chồng lấn & nối đuôi ngân nguyên âm CTC ĐỘC LẬP theo từng lớp giọng
    # (CTC chỉ phát đỉnh ký tự ~70-130ms nên thường cắt cụt cả khoảng hở trong câu lẫn khúc ngân dài ở cuối câu!)
    by_track: Dict[int, List[Dict[str, Any]]] = {}
    for w in calibrated:
        by_track.setdefault(int(w.get("track", 1)), []).append(w)

    base_sustain_thresh = max(noise_floor * 2.2, p95 * 0.06) if len(rms) > 5 else 0.0

    def _extend_word_sustain_rms(word_obj: Dict[str, Any], hard_limit: float, max_silent_frames: int = 5) -> None:
        if len(rms) <= 5 or hard_limit <= word_obj["end"] + 0.015:
            return
        cap_end = min(hard_limit, word_obj["start"] + 4.0)
        if cap_end <= word_obj["end"] + 0.015:
            return
        wi0 = max(0, min(len(rms) - 1, int(word_obj["start"] / hop_sec)))
        wi1 = max(wi0 + 1, min(len(rms), int(word_obj["end"] / hop_sec) + 1))
        word_peak = float(np.max(rms[wi0:wi1])) if wi1 > wi0 else 0.0
        thresh = max(base_sustain_thresh, word_peak * 0.14)

        i_start = max(0, min(len(rms) - 1, int(word_obj["end"] / hop_sec)))
        i_limit = max(i_start, min(len(rms), int(cap_end / hop_sec) + 1))
        silent_run = 0
        last_active = i_start
        for k in range(i_start, i_limit):
            if rms[k] >= thresh:
                last_active = k
                silent_run = 0
            else:
                silent_run += 1
                if silent_run >= max_silent_frames:
                    break
        new_end = min(cap_end, (last_active + 1) * hop_sec)
        if new_end > word_obj["end"] + 0.01:
            word_obj["end"] = round(new_end, 3)
            if len(rms_norm) > 5:
                i0 = max(0, min(len(rms_norm) - 1, int(word_obj["start"] / hop_sec)))
                i1 = max(i0 + 1, min(len(rms_norm), int(word_obj["end"] / hop_sec) + 1))
                word_obj["vocal_rms"] = round(float(np.mean(rms_norm[i0:i1])), 3)

    for tr_words in by_track.values():
        for i in range(len(tr_words) - 1):
            cur, nxt = tr_words[i], tr_words[i + 1]
            if cur["end"] > nxt["start"]:
                if nxt["start"] - cur["start"] >= 0.06:
                    cur["end"] = round(nxt["start"] - 0.01, 3)
                else:
                    mid = (cur["start"] + nxt["start"]) * 0.5
                    cur["end"] = round(max(cur["start"] + 0.04, mid), 3)
                    nxt["start"] = round(min(duration - 0.04, cur["end"] + 0.01), 3)
                    nxt["end"] = round(min(duration, max(nxt["start"] + 0.04, nxt["end"])), 3)
            else:
                gap = nxt["start"] - cur["end"]
                same_line = cur["line"] == nxt["line"]
                if same_line and 0.015 < gap <= 0.22:
                    # Nối liền mạch các âm tiết liên tiếp trong cùng 1 câu để không nhấp nháy ở đoạn hát nhanh
                    cur["end"] = round(nxt["start"] - 0.015, 3)
                    if len(rms_norm) > 5:
                        i0 = max(0, min(len(rms_norm) - 1, int(cur["start"] / hop_sec)))
                        i1 = max(i0 + 1, min(len(rms_norm), int(cur["end"] / hop_sec) + 1))
                        cur["vocal_rms"] = round(float(np.mean(rms_norm[i0:i1])), 3)
                elif gap > 0.02:
                    # Kéo theo đúng đuôi ngân giọng hát thực tế (cả từ ngân giữa câu lẫn từ ngân dài cuối câu!)
                    margin = 0.02 if same_line else 0.03
                    _extend_word_sustain_rms(cur, hard_limit=round(nxt["start"] - margin, 3), max_silent_frames=5)
                if nxt["end"] <= nxt["start"]:
                    nxt["end"] = round(min(duration, nxt["start"] + 0.04), 3)

        # Từ cuối cùng của cả bài hát: cũng kéo hết đuôi ngân thực tế (VD "giấc mơ~~~")
        if tr_words:
            last_w = tr_words[-1]
            if last_w["end"] <= last_w["start"]:
                last_w["end"] = round(min(duration, last_w["start"] + 0.04), 3)
            _extend_word_sustain_rms(last_w, hard_limit=round(duration, 3), max_silent_frames=6)

    calibrated.sort(key=lambda w: (float(w["start"]), int(w.get("track", 1)), int(w["id"])))
    for new_id, w in enumerate(calibrated, start=1):
        w["id"] = new_id
    return calibrated


def build_lines_structure(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_line: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for w in words:
        key = (int(w.get("line", 1)), int(w.get("track", 1)))
        by_line.setdefault(key, []).append(w)

    raw_lines: List[Dict[str, Any]] = []
    for (ln_no, track_no), ln_words in by_line.items():
        ln_words_sorted = sorted(ln_words, key=lambda x: (float(x["start"]), int(x["id"])))
        src = next((w.get("source") for w in ln_words_sorted if w.get("source")), None)
        entry: Dict[str, Any] = {
            "line": ln_no,
            "track": track_no,
            "text": " ".join(w["text"] for w in ln_words_sorted),
            "start": ln_words_sorted[0]["start"],
            "end": ln_words_sorted[-1]["end"],
            "overlap": False,
            "words": ln_words_sorted,
        }
        if src:
            entry["source"] = src
        raw_lines.append(entry)

    raw_lines.sort(key=lambda ln: (float(ln["start"]), int(ln["track"]), int(ln["line"])))
    # Đánh dấu các câu thực sự chồng thời gian với một câu thuộc lớp giọng khác
    for i, a in enumerate(raw_lines):
        for j, b in enumerate(raw_lines):
            if i == j or a["track"] == b["track"]:
                continue
            ov = min(float(a["end"]), float(b["end"])) - max(float(a["start"]), float(b["start"]))
            if ov >= 0.15:
                a["overlap"] = True
                break
    return raw_lines


def format_word_lrc(song_name: str, words: List[Dict[str, Any]]) -> str:
    def _fmt(sec: float) -> str:
        sec = max(0.0, float(sec))
        m = int(sec // 60)
        return f"{m:02d}:{sec - m * 60:05.2f}"

    rows = [f"[ti:{song_name}]", "[by:LyricSync Studio]"]
    for ln in build_lines_structure(words):
        chunks = [f"<{_fmt(w['start'])}>{w['text']}" for w in ln["words"]]
        prefix = f"[{_fmt(ln['start'])}]"
        if int(ln.get("track", 1)) > 1:
            rows.append(prefix + "[v2] " + " ".join(chunks))
        else:
            rows.append(prefix + " ".join(chunks))
    return "\n".join(rows) + "\n"
