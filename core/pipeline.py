#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pipeline hợp nhất: có lyric -> CTC 20ms; không có lyric -> Whisper + CTC 20ms; luôn chạy Verification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .aligner import (
    CTCForcedAligner,
    build_lines_structure,
    calibrate_singing_timestamps,
    format_word_lrc,
    parse_lyrics_lines,
    transcribe_audio_only,
)
from .audio import (
    check_ffmpeg,
    compute_waveform_peaks,
    extract_preview_audio,
    extract_wav_16k,
    read_wav_float32,
    separate_vocals_demucs,
)
from .hardware import HardwareProfile, detect_hardware
from .lyric_lookup import (
    extract_clean_song_queries,
    fetch_reference_lyric_pool,
    lookup_official_lyrics,
    repair_mashup_lyrics_with_pool,
    scan_windowed_shazam_titles,
)
from .smart_mix import (
    align_mix_blocks_with_ctc,
    extract_sung_mix_blocks,
    should_auto_smart_mix,
)
from .verifier import verify_alignment


def _align_words_dual_aware(
    aligner: CTCForcedAligner,
    vocal_samples: Any,
    words_in: List[Dict[str, Any]],
    sr: int,
    duration: float,
) -> List[Dict[str, Any]]:
    """
    Căn chỉnh CTC 20ms hỗ trợ cả đơn giọng lẫn chồng lời (`Câu 1 || Câu 2`):
      - Nếu chỉ có track 1 -> chạy thẳng 1 lượt như cũ.
      - Nếu có cặp chồng lời (`track=2` với `overlap_pair`) -> căn track 1 toàn bài, lấy đúng
        khung giây [start, end] của câu lớp 1 trong từng cặp rồi căn lớp 2 song song trên cùng emission GPU!
    """
    t1_words = [w for w in words_in if int(w.get("track", 1)) == 1]
    t2_words = [w for w in words_in if int(w.get("track", 1)) > 1]
    if not t2_words:
        return aligner.align_words(vocal_samples, words_in, sr=sr, time_offset=0.0)

    full_em, sec_per_frame = aligner.compute_emissions(vocal_samples, sr=sr)
    total_frames = full_em.shape[0]
    aligned_t1 = aligner.align_words(
        vocal_samples, t1_words, sr=sr, time_offset=0.0, precomputed_emissions=(full_em, sec_per_frame)
    )

    # Xác định khung thời gian [t0, t1] của từng cặp chồng lời từ kết quả lớp 1
    pair_windows: Dict[int, Tuple[float, float]] = {}
    for w in aligned_t1:
        pid = w.get("overlap_pair")
        if pid is not None:
            s, e = float(w["start"]), float(w["end"])
            if pid not in pair_windows:
                pair_windows[pid] = (s, e)
            else:
                pair_windows[pid] = (min(pair_windows[pid][0], s), max(pair_windows[pid][1], e))

    t2_by_pair: Dict[int, List[Dict[str, Any]]] = {}
    for w in t2_words:
        t2_by_pair.setdefault(int(w.get("overlap_pair", 0)), []).append(w)

    aligned_t2: List[Dict[str, Any]] = []
    for pid, grp in t2_by_pair.items():
        if pid in pair_windows:
            s0 = max(0.0, pair_windows[pid][0] - 0.35)
            s1 = min(duration, pair_windows[pid][1] + 0.35)
        else:
            s0, s1 = 0.0, duration
        f0 = max(0, min(total_frames - 1, int(s0 / sec_per_frame)))
        f1 = max(f0 + 1, min(total_frames, int(s1 / sec_per_frame) + 1))
        seg_samples = vocal_samples[int(s0 * sr) : int(s1 * sr)]
        aligned_t2.extend(
            aligner.align_words(
                seg_samples,
                grp,
                sr=sr,
                time_offset=f0 * sec_per_frame,
                precomputed_emissions=(full_em[f0:f1], sec_per_frame),
            )
        )
    return aligned_t1 + aligned_t2


def build_word_sync_payload(
    song_name: str,
    duration: float,
    mode: str,
    words: List[Dict[str, Any]],
    verification: Dict[str, Any],
    hw: HardwareProfile,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Định dạng chuẩn word_sync.json: gọn, rõ ràng, sẵn sàng cho AI lẫn mọi công cụ dựng video."""
    return {
        "schema": "lyric-sync/v2",
        "song": song_name,
        "duration": round(duration, 3),
        "mode": mode,
        "hardware": {
            "device": hw.device,
            "label": hw.device_label,
            "gpu_name": hw.gpu_name,
        },
        "meta": extra_meta or {},
        "verification": verification,
        "lines": build_lines_structure(words),
        "words": words,
    }


def run_sync_pipeline(
    media_path: Path,
    out_dir: Path,
    lyrics_text: str = "",
    model_key: str = "vi",
    use_demucs: bool = True,
    lead_offset_ms: float = -30.0,
    lyric_mode: str = "auto",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    Chạy quy trình đồng bộ lời từng từ khép kín:
      - Nếu có lyrics_text (.txt hoặc .lrc):
          * lyric_mode='exact' -> CTC Forced Alignment 20ms trực tiếp.
          * lyric_mode='smart_mix' -> Trích đúng đoạn hát từ kho lời 1 bài remix hoặc 2+ bài mashup -> CTC 20ms.
          * lyric_mode='auto' -> Tự nhận diện (mật độ từ / phân cách bài / tự nâng tầng nếu CTC trực tiếp FAIL).
      - Nếu bỏ trống lyrics_text -> chế độ audio_only (ShazamIO+LRCLIB -> Mashup RAG -> AI chuyên hát).
      - Luôn chạy Verification 6 tiêu chí trước khi xuất file word_sync.json.
    """
    t0 = time.perf_counter()

    def report(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    check_ffmpeg()
    hw = detect_hardware()
    if not media_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file nhạc: {media_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    words_in = parse_lyrics_lines(lyrics_text) if lyrics_text.strip() else []
    mode = "with_lyrics" if words_in else "audio_only"

    report(0.08, f"Đang tách audio 16kHz ({hw.device_label})...")
    wav_16k = extract_wav_16k(media_path, work_dir / "audio_16k.wav")
    preview_audio = extract_preview_audio(media_path, out_dir / "preview_audio.m4a")

    align_wav = wav_16k
    demucs_ok = False
    if use_demucs:
        report(0.22, f"Đang tách giọng hát sạch bằng Demucs ({hw.device_label})...")
        align_wav, demucs_ok = separate_vocals_demucs(
            wav_16k, work_dir, hw=hw, log_cb=lambda m: report(0.32, m)
        )

    vocal_samples, sr, duration = read_wav_float32(align_wav)
    waveform_peaks = compute_waveform_peaks(vocal_samples, num_bars=420)

    extra_meta: Dict[str, Any] = {
        "demucs": demucs_ok,
        "lead_offset_ms": lead_offset_ms,
        "ctc_model": model_key,
    }

    def _run_user_smart_mix(aligner_obj: Optional[CTCForcedAligner] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Optional[int]]:
        report(0.45, f"Chế độ Remix/Mashup — đang phân tích bản đồ giọng hát ({hw.device_label})...")
        segs, used_w = transcribe_audio_only(
            align_wav,
            hw=hw,
            language="vi" if model_key == "vi" else "auto",
            log_cb=lambda m: report(0.58, m),
        )
        extra_meta["whisper_model"] = used_w
        if not segs:
            return [], {}, None

        report(0.68, "Đang đối chiếu kho lời bạn cung cấp để lọc đúng các đoạn thực tế được hát...")
        blocks, mstats = extract_sung_mix_blocks(
            segs, lyrics_text, log_cb=lambda m: report(0.74, m)
        )
        if not blocks or mstats.get("coverage", 0.0) < 0.25:
            return [], mstats, None

        report(0.78, f"Đã trích {mstats.get('total_words', 0)} từ khớp thực tế — đang khóa CTC 20ms...")
        al = aligner_obj or CTCForcedAligner(model_key=model_key, hw=hw, log_cb=lambda m: report(0.80, m))
        extra_meta["ctc_model"] = al.model_id
        aligned_mix = align_mix_blocks_with_ctc(al, vocal_samples, sr=sr, duration=duration, blocks=blocks)
        return aligned_mix, mstats, len(aligned_mix)

    if mode == "with_lyrics":
        auto_mix, auto_reason = should_auto_smart_mix(lyrics_text, duration) if lyric_mode == "auto" else (False, "")
        want_smart_mix = (lyric_mode == "smart_mix") or auto_mix
        if want_smart_mix:
            if auto_reason:
                report(0.40, f"Tự chuyển chế độ Remix/Mashup ({auto_reason})...")
            aligner = CTCForcedAligner(model_key=model_key, hw=hw, log_cb=lambda m: report(0.42, m))
            extra_meta["ctc_model"] = aligner.model_id
            mix_aligned, mix_stats, mix_expected = _run_user_smart_mix(aligner_obj=aligner)
            if mix_aligned:
                extra_meta["lyric_source"] = "user_smart_mix"
                extra_meta["smart_mix_stats"] = mix_stats
                raw_aligned = mix_aligned
                expected_count: Optional[int] = mix_expected
            else:
                # Fallback về CTC trực tiếp nếu lời dán không khớp đoạn nào
                extra_meta["lyric_source"] = "user_lyrics"
                report(0.78, f"Đang căn chỉnh CTC 20ms trực tiếp cho {len(words_in)} từ...")
                raw_aligned = _align_words_dual_aware(aligner, vocal_samples, words_in, sr=sr, duration=duration)
                expected_count = len(words_in)
        else:
            extra_meta["lyric_source"] = "user_lyrics"
            report(0.55, f"Đang căn chỉnh CTC 20ms cho {len(words_in)} từ ({hw.device_label})...")
            aligner = CTCForcedAligner(model_key=model_key, hw=hw, log_cb=lambda m: report(0.60, m))
            extra_meta["ctc_model"] = aligner.model_id
            raw_aligned = _align_words_dual_aware(aligner, vocal_samples, words_in, sr=sr, duration=duration)
            expected_count = len(words_in)

            # Lưới an toàn: nếu ở chế độ 'auto' mà CTC trực tiếp FAIL hoặc tin cậy < 34% (dấu hiệu bản remix đảo đoạn cùng thời lượng)
            # -> tự động thử Smart Mix và chỉ nhận nếu điểm kiểm định cao hơn hẳn!
            if lyric_mode == "auto" and duration >= 15.0:
                trial_words = calibrate_singing_timestamps(
                    raw_aligned, vocal_samples, sr=sr, lead_offset_ms=lead_offset_ms
                )
                trial_ver = verify_alignment(
                    trial_words, duration=duration, vocal_samples=vocal_samples, sr=sr, expected_word_count=expected_count
                )
                # Lưới an toàn: nếu CTC trực tiếp FAIL, hoặc tin cậy thấp (< 44%), hoặc có dấu hiệu ép từ không hát
                # (pacing bị dồn chữ <45ms hoặc vocal_energy < 85%) -> tự nâng tầng sang Smart Mix lọc bỏ đoạn không hát!
                has_cram_or_silent = any(
                    c["id"] in ("pacing", "vocal_energy") and c["status"] != "PASS"
                    for c in trial_ver["checks"]
                )
                if (
                    trial_ver["status"] == "FAIL"
                    or trial_ver["stats"]["avg_confidence"] < 0.44
                    or has_cram_or_silent
                ):
                    report(0.66, "Phát hiện khả năng bản nhạc remix đảo/lặp đoạn — tự động chạy bộ lọc Remix/Mashup...")
                    mix_aligned, mix_stats, mix_expected = _run_user_smart_mix(aligner_obj=aligner)
                    if mix_aligned:
                        mix_cal = calibrate_singing_timestamps(
                            mix_aligned, vocal_samples, sr=sr, lead_offset_ms=lead_offset_ms
                        )
                        mix_ver = verify_alignment(
                            mix_cal, duration=duration, vocal_samples=vocal_samples, sr=sr, expected_word_count=mix_expected
                        )
                        if mix_ver["score"] > trial_ver["score"] or (
                            mix_ver["stats"]["avg_confidence"] > trial_ver["stats"]["avg_confidence"] + 0.08
                        ):
                            extra_meta["lyric_source"] = "user_smart_mix"
                            extra_meta["smart_mix_stats"] = mix_stats
                            extra_meta["auto_escalated"] = True
                            raw_aligned = mix_aligned
                            expected_count = mix_expected
    else:
        # Tầng 1 (0 API key): Nhận diện bài hát nguyên bản qua ShazamIO + tra lời gốc LRCLIB
        report(0.36, "Chế độ chỉ có nhạc — đang kiểm tra lời gốc (ShazamIO + LRCLIB)...")
        official_hit, shazam_titles = lookup_official_lyrics(
            media_path, duration_sec=duration, log_cb=lambda m: report(0.40, m)
        )
        official_words = parse_lyrics_lines(official_hit["lyrics"]) if official_hit else []

        if official_hit and len(official_words) >= 8:
            extra_meta["lyric_source"] = "shazam+lrclib"
            extra_meta["matched_track"] = f"{official_hit['title']} — {official_hit['artist']}"
            report(0.58, f"Khớp lời gốc ({len(official_words)} từ) — đang khóa CTC 20ms ({hw.device_label})...")
            aligner = CTCForcedAligner(model_key=model_key, hw=hw, log_cb=lambda m: report(0.65, m))
            extra_meta["ctc_model"] = aligner.model_id
            raw_aligned = aligner.align_words(vocal_samples, official_words, sr=sr, time_offset=0.0)
            expected_count = len(official_words)
        else:
            # Tầng 1.5 + 2 (Mashup / Remix / Clip cắt ngắn / Cover):
            # 1) Chạy AI chuyên lời hát tiếng Việt để lấy khung lời & thứ tự hát thực tế
            report(0.45, f"Đang tự nghe lời bằng AI chuyên hát ({hw.device_label})...")
            segments, used_whisper = transcribe_audio_only(
                align_wav, hw=hw, language="vi" if model_key == "vi" else "auto",
                log_cb=lambda m: report(0.56, m),
            )
            extra_meta["whisper_model"] = used_whisper
            if not segments:
                raise RuntimeError("Không nhận diện được lời hát nào trong file âm thanh này.")

            # 2) Quét Shazam đa cửa sổ + tên file -> nạp kho lời gốc LRCLIB -> phục hồi Smith-Waterman đa bài
            report(0.62, "Đang đối chiếu kho lời gốc LRCLIB để phục hồi chuẩn từng đoạn...")
            all_titles = scan_windowed_shazam_titles(
                media_path, duration_sec=duration, existing_titles=shazam_titles,
                log_cb=lambda m: report(0.65, m),
            )
            queries = extract_clean_song_queries(all_titles, filename_stem=media_path.stem)
            ref_pool = fetch_reference_lyric_pool(queries, log_cb=lambda m: report(0.68, m)) if queries else []
            repaired_text, matched_tracks, repair_cov = repair_mashup_lyrics_with_pool(
                segments, ref_pool, log_cb=lambda m: report(0.71, m)
            )
            repaired_words = parse_lyrics_lines(repaired_text) if repaired_text else []

            report(0.74, "Đang khóa lại mốc từng từ bằng CTC 20ms...")
            aligner = CTCForcedAligner(model_key=model_key, hw=hw, log_cb=lambda m: report(0.76, m))
            extra_meta["ctc_model"] = aligner.model_id

            if repaired_words and repair_cov >= 0.35:
                # Lời đã được phục hồi chuẩn từ kho gốc LRCLIB -> chạy thẳng CTC toàn bài cho khớp mượt nhất!
                extra_meta["lyric_source"] = "mashup_lrclib_rag"
                extra_meta["matched_tracks"] = matched_tracks
                extra_meta["repair_coverage"] = repair_cov
                raw_aligned = aligner.align_words(vocal_samples, repaired_words, sr=sr, time_offset=0.0)
                expected_count = len(repaired_words)
            else:
                extra_meta["lyric_source"] = "ai_asr"
                raw_aligned = []
                try:
                    full_em, sec_per_frame = aligner.compute_emissions(vocal_samples, sr=sr)
                    total_frames = full_em.shape[0]
                    pad_sec = 0.55
                    for seg in segments:
                        s0 = max(0.0, seg["start"] - pad_sec)
                        s1 = min(duration, seg["end"] + pad_sec)
                        f0 = max(0, min(total_frames - 1, int(s0 / sec_per_frame)))
                        f1 = max(f0 + 1, min(total_frames, int(s1 / sec_per_frame) + 1))
                        seg_samples = vocal_samples[int(s0 * sr): int(s1 * sr)]
                        try:
                            raw_aligned.extend(
                                aligner.align_words(
                                    seg_samples,
                                    seg["words"],
                                    sr=sr,
                                    time_offset=f0 * sec_per_frame,
                                    precomputed_emissions=(full_em[f0:f1], sec_per_frame),
                                )
                            )
                        except Exception:
                            raw_aligned.extend(seg["words"])
                except Exception:
                    for seg in segments:
                        raw_aligned.extend(seg["words"])
                expected_count = None

    report(0.86, "Đang hiệu chỉnh điểm bắt đầu âm tiết (Onset Trimming)...")
    final_words = calibrate_singing_timestamps(
        raw_aligned, vocal_samples, sr=sr, lead_offset_ms=lead_offset_ms
    )

    report(0.93, "Đang chạy cổng Verification kiểm định chất lượng 6 tiêu chí...")
    verification = verify_alignment(
        final_words,
        duration=duration,
        vocal_samples=vocal_samples,
        sr=sr,
        expected_word_count=expected_count,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    extra_meta["elapsed_sec"] = elapsed
    payload = build_word_sync_payload(
        song_name=media_path.stem,
        duration=duration,
        mode=mode,
        words=final_words,
        verification=verification,
        hw=hw,
        extra_meta=extra_meta,
    )

    json_path = out_dir / "word_sync.json"
    lrc_path = out_dir / "word_sync.lrc"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lrc_path.write_text(format_word_lrc(media_path.stem, final_words), encoding="utf-8")

    report(1.0, f"Hoàn tất trong {elapsed:.1f}s — Verification: {verification['status']} ({verification['score']}/100).")
    return {
        "payload": payload,
        "peaks": waveform_peaks,
        "preview_audio": str(preview_audio),
        "json_path": str(json_path),
        "lrc_path": str(lrc_path),
        "vocals_wav": str(align_wav),
    }


def realign_with_edited_lyrics(
    vocals_wav: Path,
    lyrics_text: str,
    song_name: str,
    duration: float,
    out_json: Path,
    out_lrc: Path,
    model_key: str = "vi",
    lead_offset_ms: float = -30.0,
    prev_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Khi người dùng sửa trực tiếp toàn bộ lời trong Verification stage:
    Tái sử dụng track giọng sạch vocals_16k.wav & model CTC đã nạp sẵn trên GPU (~2–3 giây)
    để khóa lại mốc 20ms và chạy lại cổng kiểm định 6 tiêu chí.
    """
    t0 = time.perf_counter()
    words_in = parse_lyrics_lines(lyrics_text)
    if not words_in:
        raise ValueError("Lời bài hát sau khi sửa đang trống.")

    hw = detect_hardware()
    vocal_samples, sr, wav_dur = read_wav_float32(vocals_wav)
    eff_dur = wav_dur if wav_dur > 0 else duration

    aligner = CTCForcedAligner(model_key=model_key, hw=hw, log_cb=lambda _: None)
    raw_aligned = _align_words_dual_aware(aligner, vocal_samples, words_in, sr=sr, duration=eff_dur)
    final_words = calibrate_singing_timestamps(
        raw_aligned, vocal_samples, sr=sr, lead_offset_ms=lead_offset_ms
    )
    verification = verify_alignment(
        final_words,
        duration=eff_dur,
        vocal_samples=vocal_samples,
        sr=sr,
        expected_word_count=len(words_in),
    )

    meta = dict(prev_meta or {})
    meta["ctc_model"] = aligner.model_id
    meta["edited_manually"] = True
    meta["realign_elapsed_sec"] = round(time.perf_counter() - t0, 2)

    payload = build_word_sync_payload(
        song_name=song_name,
        duration=eff_dur,
        mode="with_lyrics",
        words=final_words,
        verification=verification,
        hw=hw,
        extra_meta=meta,
    )
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_lrc.write_text(format_word_lrc(song_name, final_words), encoding="utf-8")
    return payload
