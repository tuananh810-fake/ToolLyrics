#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tầng tra lời & phục hồi lời gốc tự động (100% miễn phí, 0 API key):
  - Tầng 1 (Bài phát hành nguyên bản): ShazamIO + LRCLIB khớp thời lượng <= 18s -> ~100% chuẩn.
  - Tầng 1.5 (Mashup / Remix / Clip cắt ngắn):
      1. Quét ShazamIO theo cửa sổ trượt (tối đa 4 cửa sổ 18s song song) + phân tách tên file.
      2. Tách các vế mashup ("A x B", "A - B") và tra LRCLIB bằng `track_name` + `q`.
      3. Đối chiếu cục bộ Smith-Waterman (theo khung ngữ âm tiếng Việt) giữa bản nghe AI (ASR)
         và kho lời gốc để thay chính xác từng đoạn bài A, bài B... mà không làm mất thứ tự mashup.
"""

from __future__ import annotations

import asyncio
import difflib
import html
import json
import re
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .aligner import strip_vietnamese
from .audio import check_ffmpeg

USER_AGENT = "LyricSyncStudio/2.3 (https://github.com/tranxuanthang/lrcget)"

_NOISE_WORDS_RE = re.compile(
    r"\b(remix|mashup|machimix|mix|cover|version|ver|feat|ft|cut\d*|soundcloud|"
    r"official|audio|mv|video|lyrics?|lyric|full|hd|win|winter|summer|spring|autumn|"
    r"speed\s*up|slowed|reverb|lofi|lo-fi|edit|tik\s*tok|tiktok|short|shorts|"
    r"dj|vinahouse|edm|vip|prod|bass|boosted|track\s*\d+|\d{4,})\b",
    flags=re.IGNORECASE,
)
_ADLIB_LINE_RE = re.compile(
    r"\b(yeah|yeh|eh|oh|ooh|hoo|la|da|na|ha|ra|woah|uh|ah)(?:[-\s]+(yeah|yeh|eh|oh|ooh|hoo|la|da|na|ha|ra|woah|uh|ah))*\b",
    flags=re.IGNORECASE,
)


def _lrclib_query(params: Dict[str, str], timeout: float = 8.0) -> List[Dict[str, Any]]:
    url = "https://lrclib.net/api/search?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            items = json.loads(resp.read().decode("utf-8", errors="ignore"))
        return items if isinstance(items, list) else []
    except Exception:
        return []


def _fetch_lrclib_exact_duration(
    title: str,
    artist: str,
    duration_sec: float,
    timeout: float = 8.0,
) -> Optional[Dict[str, Any]]:
    """Tra cứu LRCLIB cho bài nguyên bản: chỉ chấp nhận khi chênh lệch thời lượng <= 18s."""
    params = {"track_name": title}
    if artist:
        params["artist_name"] = artist
    items = _lrclib_query(params, timeout=timeout)
    if not items and artist:
        items = _lrclib_query({"track_name": title}, timeout=timeout)

    best_item = None
    best_diff = 9999.0
    for it in items:
        lrc_txt = (it.get("syncedLyrics") or it.get("plainLyrics") or "").strip()
        if not lrc_txt:
            continue
        it_dur = float(it.get("duration") or 0.0)
        diff = abs(it_dur - duration_sec) if (it_dur > 0 and duration_sec > 0) else 999.0
        if diff <= 18.0 and diff < best_diff:
            best_diff = diff
            best_item = it

    if not best_item:
        return None

    lyrics_text = (best_item.get("plainLyrics") or best_item.get("syncedLyrics") or "").strip()
    if not lyrics_text:
        return None

    return {
        "source": "shazam+lrclib",
        "title": best_item.get("trackName") or title,
        "artist": best_item.get("artistName") or artist,
        "lrclib_duration": float(best_item.get("duration") or 0.0),
        "duration_diff_sec": round(best_diff, 1),
        "lyrics": lyrics_text,
    }


async def _recognize_single_clip(audio_path: Path, timeout: float = 12.0) -> Optional[Dict[str, Any]]:
    from shazamio import Shazam

    shazam = Shazam()
    try:
        out = await asyncio.wait_for(shazam.recognize(str(audio_path)), timeout=timeout)
    except Exception:
        return None
    finally:
        client = getattr(shazam, "http_client", None)
        if client is not None and hasattr(client, "close"):
            try:
                await client.close()
            except Exception:
                pass

    track = out.get("track") if isinstance(out, dict) else None
    if not track:
        return None
    title = (track.get("title") or "").strip()
    artist = (track.get("subtitle") or "").strip()
    if not title:
        return None
    return {"title": title, "artist": artist}


def _run_async(coro):
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def lookup_official_lyrics(
    audio_path: Path,
    duration_sec: float,
    log_cb: Callable[[str], None] = print,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """
    Tầng 1: Nhận diện bài hát nguyên bản qua ShazamIO + LRCLIB (khớp thời lượng <= 18s).
    Đồng thời trả về danh sách tên bài phát hiện được (raw_titles) để tái sử dụng nếu cần chạy Tầng 1.5.
    """
    try:
        import shazamio  # noqa: F401
    except ImportError:
        return None, []

    raw_titles: List[str] = []
    log_cb("Đang nhận diện vân tay âm thanh (ShazamIO) & tra lời gốc LRCLIB...")
    sh = _run_async(_recognize_single_clip(audio_path, timeout=12.0))
    if not sh:
        log_cb("Không khớp 1 bài nguyên bản — sẽ quét đa cửa sổ cho mashup/clip cắt.")
        return None, raw_titles

    title, artist = sh["title"], sh["artist"]
    raw_titles.append(title)
    hit = _fetch_lrclib_exact_duration(title, artist, duration_sec=duration_sec, timeout=8.0)
    if hit:
        log_cb(
            f"Đã tìm thấy lời gốc chuẩn: '{hit['title']} — {hit['artist']}' "
            f"(lệch thời lượng {hit['duration_diff_sec']}s) -> khóa CTC 20ms."
        )
        return hit, raw_titles

    log_cb(
        f"Nhận diện '{title} — {artist}' nhưng thời lượng khác bản gốc "
        f"(mashup/remix/clip cắt) — kích hoạt bộ phục hồi lời mashup."
    )
    return None, raw_titles


def scan_windowed_shazam_titles(
    audio_path: Path,
    duration_sec: float,
    existing_titles: Optional[List[str]] = None,
    log_cb: Callable[[str], None] = print,
) -> List[str]:
    """Quét ShazamIO theo tối đa 4 cửa sổ trượt 18s song song để nhận diện các bài thành phần trong mashup."""
    titles: List[str] = list(existing_titles or [])
    try:
        import shazamio  # noqa: F401
    except ImportError:
        return titles

    ffmpeg, _ = check_ffmpeg()
    win_len = 18.0
    if duration_sec <= 22.0:
        starts = [0.0]
    else:
        max_windows = 4
        step = max(16.0, (duration_sec - win_len) / float(max(1, max_windows - 1)))
        starts = []
        pos = 0.0
        while pos < duration_sec - 8.0 and len(starts) < max_windows:
            starts.append(round(pos, 1))
            pos += step

    log_cb(f"Đang quét Shazam đa cửa sổ ({len(starts)} phân đoạn) để tìm các bài gốc trong mashup/clip...")

    async def _scan_all(clip_paths: List[Path]) -> List[Optional[Dict[str, Any]]]:
        # Stagger nhẹ 0.35s giữa các request để tránh Shazam rate-limit (429) khi gửi đồng thời
        results_list: List[Optional[Dict[str, Any]]] = []
        for idx, cp in enumerate(clip_paths):
            if idx > 0:
                await asyncio.sleep(0.35)
            r = await _recognize_single_clip(cp, timeout=11.0)
            results_list.append(r)
        return results_list

    with tempfile.TemporaryDirectory(prefix="lsync_shz_") as td:
        clips: List[Path] = []
        for idx, s0 in enumerate(starts):
            out_wav = Path(td) / f"w_{idx}.wav"
            res = subprocess.run(
                [ffmpeg, "-y", "-ss", str(s0), "-t", str(win_len), "-i", str(audio_path), "-vn", "-ac", "1", "-ar", "16000", str(out_wav)],
                capture_output=True,
            )
            if res.returncode == 0 and out_wav.exists():
                clips.append(out_wav)
        if not clips:
            return titles
        results = _run_async(_scan_all(clips))
        for r in results:
            if r and r.get("title"):
                t = r["title"]
                if t.lower() not in {x.lower() for x in titles}:
                    titles.append(t)

    return titles


def extract_clean_song_queries(raw_titles: List[str], filename_stem: str = "") -> List[str]:
    """Tách tên bài sạch từ tiêu đề mashup ('A x B', 'A - B') và tên file (tách vế TRƯỚC khi lọc từ nhiễu)."""
    inputs = [*raw_titles]
    if filename_stem:
        inputs.append(filename_stem.replace("_", " "))

    queries: List[str] = []
    seen_low: set[str] = set()
    for raw in inputs:
        if not raw:
            continue
        cleaned = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", raw)
        # Tách theo dấu nối mashup TRƯỚC khi bỏ 'Track 06' / 'soundcloud' để không dính chữ 'x ' ở đầu!
        parts = re.split(r"\s+[xX×&+]\s+|\s*[-|–—/]\s*", cleaned)
        for p in parts:
            p = _NOISE_WORDS_RE.sub(" ", p)
            p = re.sub(r"[\.\…_]+", " ", p)
            p = re.sub(r"^[xX×&+]+\s+|\s+[xX×&+]+$", " ", p)
            p = re.sub(r"\s+", " ", p).strip()
            low = p.lower()
            if len(p) >= 4 and len(p.split()) <= 10 and low not in seen_low:
                seen_low.add(low)
                queries.append(p)
    return queries[:10]


def _clean_ref_lyrics_lines(raw_lrc: str) -> List[str]:
    """Làm sạch lời LRCLIB: bỏ mốc thời gian, bỏ ad-lib trong ngoặc và tiếng đệm yeah-eh-yeah."""
    out: List[str] = []
    for raw_ln in raw_lrc.splitlines():
        ln = re.sub(r"[\[<]\d{1,3}:\d{2}(?:[.,]\d{1,3})?[\]>]", " ", raw_ln)
        ln = re.sub(r"\([^)]*\)", " ", ln)
        ln = _ADLIB_LINE_RE.sub(" ", ln)
        toks = [w.strip(" ,.!?;:\"'“”‘’…-–—()[]{}") for w in ln.split()]
        toks = [w for w in toks if w]
        if toks:
            out.append(" ".join(toks))
    return out


def _expand_fallback_queries(q: str) -> List[str]:
    """Nếu tên bài dính tag DJ/producer ở đầu hoặc cuối (vd 'Noi Nay Co Anh ATOM'), tạo biến thể cắt gọn."""
    toks = q.split()
    out: List[str] = []
    if len(toks) >= 4:
        out.append(" ".join(toks[:-1]))   # bỏ 1 từ đuôi (vd 'ATOM')
        out.append(" ".join(toks[1:]))    # bỏ 1 từ đầu (vd tên DJ đứng trước)
    if len(toks) >= 5:
        out.append(" ".join(toks[:-2]))   # bỏ 2 từ đuôi
    # Bỏ từ viết HOA toàn bộ (thường là nghệ danh DJ: ATOM, KICM, REMIX...) nếu xen kẽ chữ thường
    if any(t.isupper() and len(t) >= 2 for t in toks) and any(not t.isupper() for t in toks):
        no_caps = " ".join(t for t in toks if not (t.isupper() and len(t) >= 2))
        if len(no_caps.split()) >= 2:
            out.insert(0, no_caps)
    return list(dict.fromkeys(x for x in out if len(x) >= 4 and x.lower() != q.lower()))


def fetch_reference_lyric_pool(
    queries: List[str],
    log_cb: Callable[[str], None] = print,
) -> List[Dict[str, Any]]:
    """Tải kho lời gốc từ LRCLIB cho tất cả các bài ứng viên (ưu tiên `track_name=` trước `q=`, có cắt tag DJ)."""
    pool: List[Dict[str, Any]] = []
    seen_tracks: set[Tuple[str, str]] = set()
    seen_fingerprints: set[str] = set()

    for q in queries:
        hits = _lrclib_query({"track_name": q}, timeout=7.0)
        if len(hits) < 2:
            hits.extend(_lrclib_query({"q": q}, timeout=7.0))

        # Nếu 0 kết quả (thường do dính tên DJ/producer ở đuôi như 'Noi Nay Co Anh ATOM') -> thử biến thể cắt gọn
        if not hits:
            for sub_q in _expand_fallback_queries(q):
                sub_hits = _lrclib_query({"track_name": sub_q}, timeout=7.0)
                if not sub_hits:
                    sub_hits = _lrclib_query({"q": sub_q}, timeout=7.0)
                if sub_hits:
                    hits.extend(sub_hits)
                    break

        added_for_q = 0
        for it in hits:
            if added_for_q >= 3:
                break
            lrc = (it.get("plainLyrics") or it.get("syncedLyrics") or "").strip()
            if not lrc:
                continue
            tn = html.unescape(str(it.get("trackName") or "").strip())
            an = html.unescape(str(it.get("artistName") or "").strip())
            key = (tn.lower(), an.lower())
            if key in seen_tracks:
                continue
            lines = _clean_ref_lyrics_lines(lrc)
            if len(lines) < 4:
                continue
            fp = strip_vietnamese(" ".join(lines[:8]))[:120]
            if fp in seen_fingerprints:
                continue
            seen_tracks.add(key)
            seen_fingerprints.add(fp)
            pool.append({"title": tn, "artist": an, "lines": lines})
            added_for_q += 1

    if pool:
        log_cb(f"Đã nạp kho lời gốc {len(pool)} bản từ LRCLIB để đối chiếu phục hồi.")
    return pool


def _phonetic_skeleton(word: str) -> str:
    """Khung ngữ âm tiếng Việt tối giản để đối chiếu chịu lỗi hát vang/reverb."""
    s = strip_vietnamese(word)
    s = re.sub(r"gi|d|r", "z", s)
    s = re.sub(r"tr|ch", "c", s)
    s = re.sub(r"x|s", "s", s)
    s = re.sub(r"k|q", "c", s)
    return s


def _smith_waterman_span(
    asr_tokens: List[str],
    ref_lines: List[str],
) -> Optional[Dict[str, Any]]:
    """Tìm đoạn lời gốc dài nhất khớp ngữ âm chặt nhất với một vùng trong danh sách từ ASR."""
    ref_tokens: List[str] = []
    ref_line_ids: List[int] = []
    for li, ln in enumerate(ref_lines):
        for w in ln.split():
            ref_tokens.append(w)
            ref_line_ids.append(li)
    if len(asr_tokens) < 6 or len(ref_tokens) < 6:
        return None

    asr_p = [_phonetic_skeleton(w) for w in asr_tokens]
    ref_p = [_phonetic_skeleton(w) for w in ref_tokens]
    n, m = len(asr_p), len(ref_p)

    # Bảng điểm cục bộ Smith-Waterman (Python thuần đủ nhanh <40ms với ~150x350 từ)
    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    BT = [[0] * (m + 1) for _ in range(n + 1)]
    best_score = 0.0
    best_pos = (0, 0)

    for i in range(1, n + 1):
        ap = asr_p[i - 1]
        h_prev = H[i - 1]
        h_cur = H[i]
        bt_cur = BT[i]
        for j in range(1, m + 1):
            rp = ref_p[j - 1]
            if ap == rp:
                sim = 2.0
            else:
                ratio = difflib.SequenceMatcher(None, ap, rp).ratio()
                sim = (2.0 * ratio - 0.8) if ratio >= 0.52 else -1.1
            d = h_prev[j - 1] + sim
            u = h_prev[j] - 0.9
            l = h_cur[j - 1] - 0.9
            if d >= u and d >= l and d > 0.0:
                h_cur[j] = d
                bt_cur[j] = 1
                if d > best_score:
                    best_score = d
                    best_pos = (i, j)
            elif u >= l and u > 0.0:
                h_cur[j] = u
                bt_cur[j] = 2
            elif l > 0.0:
                h_cur[j] = l
                bt_cur[j] = 3

    i, j = best_pos
    a_end, r_end = i, j
    exact_matches = 0
    steps = 0
    while i > 0 and j > 0 and BT[i][j] != 0:
        b = BT[i][j]
        if b == 1:
            if asr_p[i - 1] == ref_p[j - 1]:
                exact_matches += 1
            steps += 1
            i -= 1
            j -= 1
        elif b == 2:
            steps += 1
            i -= 1
        else:
            steps += 1
            j -= 1
    a_start, r_start = i, j
    span_len = a_end - a_start
    if span_len < 8 or r_end <= r_start:
        return None

    avg_score = best_score / float(max(1, span_len))
    match_ratio = exact_matches / float(max(1, span_len))
    # Ngưỡng an toàn chống ghép nhầm bài không liên quan
    if avg_score < 0.85 or match_ratio < 0.42:
        return None

    first_ln = ref_line_ids[r_start]
    last_ln = ref_line_ids[r_end - 1]
    excerpt_lines = list(ref_lines[first_ln : last_ln + 1])

    # Xử lý điểm cắt mashup giữa câu (DJ nối ngang từ giữa dòng của bài B):
    # Nếu bỏ qua >= 3 từ đầu của dòng đầu tiên thì cắt đúng từ điểm khớp `r_start` thay vì chèn từ không hát!
    first_ln_toks = excerpt_lines[0].split()
    first_ln_pos = sum(1 for k in range(r_start) if ref_line_ids[k] == first_ln)
    if first_ln_pos >= 3 and first_ln_pos < len(first_ln_toks):
        trimmed = first_ln_toks[first_ln_pos:]
        if trimmed:
            trimmed[0] = trimmed[0][0].upper() + trimmed[0][1:]
            excerpt_lines[0] = " ".join(trimmed)
    elif len(first_ln_toks) >= 4 and (len(first_ln_toks) - first_ln_pos) <= 1 and len(excerpt_lines) > 1:
        excerpt_lines.pop(0)

    # Tương tự ở cuối đoạn cắt: nếu bỏ trống >= 3 từ cuối của dòng cuối thì cắt gọn tại `r_end`
    last_ln_toks = excerpt_lines[-1].split()
    last_ln_used = sum(1 for k in range(r_start, r_end) if ref_line_ids[k] == last_ln)
    if (len(last_ln_toks) - last_ln_used) >= 3 and last_ln_used >= 2:
        excerpt_lines[-1] = " ".join(last_ln_toks[:last_ln_used])
    elif len(last_ln_toks) >= 4 and last_ln_used <= 1 and len(excerpt_lines) > 1:
        excerpt_lines.pop()

    return {
        "asr_start": a_start,
        "asr_end": a_end,
        "score": round(best_score, 2),
        "avg_score": round(avg_score, 3),
        "match_ratio": round(match_ratio, 3),
        "excerpt_lines": excerpt_lines,
    }


def repair_mashup_lyrics_with_pool(
    asr_segments: List[Dict[str, Any]],
    ref_pool: List[Dict[str, Any]],
    log_cb: Callable[[str], None] = print,
) -> Tuple[Optional[str], List[str], float]:
    """
    Phục hồi lặp đa bài (Iterative Multi-Song Smith-Waterman):
      - Tìm đoạn ASR khớp mạnh nhất với bài A -> chốt vào ranh giới câu ASR gần nhất -> thay bằng lời gốc chuẩn.
      - Tiếp tục tìm trên các phần ASR còn lại cho bài B, bài C...
      - Giữ nguyên ASR cho những câu thật sự chưa có trong kho lời gốc.
    Trả về (repaired_full_lyrics_text | None, danh_sach_bai_da_khop, ti_le_tu_duoc_phuc_hoi).
    """
    if not asr_segments:
        return None, [], 0.0

    # Lập danh sách từ phẳng + đánh dấu ranh giới câu ASR để cắt không bị rơi từ lẻ ở mép nối
    flat_words: List[str] = []
    word_seg_idx: List[int] = []
    seg_bounds: List[Tuple[int, int]] = []
    for s_idx, seg in enumerate(asr_segments):
        s_start = len(flat_words)
        for w in seg.get("words", []):
            txt = str(w.get("text", "")).strip()
            if txt:
                flat_words.append(txt)
                word_seg_idx.append(s_idx)
        seg_bounds.append((s_start, len(flat_words)))

    total_words = len(flat_words)
    if total_words < 8:
        return None, [], 0.0

    # Theo dõi các vùng chưa được phục hồi dưới dạng danh sách khoảng [lo, hi)
    unrepaired: List[Tuple[int, int]] = [(0, total_words)]
    replacements: List[Tuple[int, int, List[str], str]] = []  # (lo, hi, lines, track_label)

    for _ in range(4):
        best_choice = None
        for r_idx, (lo, hi) in enumerate(unrepaired):
            if hi - lo < 8:
                continue
            sub_toks = flat_words[lo:hi]
            for tr in ref_pool:
                m = _smith_waterman_span(sub_toks, tr["lines"])
                if not m:
                    continue
                if best_choice is None or m["score"] > best_choice["score"]:
                    best_choice = {
                        **m,
                        "range_idx": r_idx,
                        "abs_start": lo + m["asr_start"],
                        "abs_end": lo + m["asr_end"],
                        "track_label": f"{tr['title']} — {tr['artist']}" if tr["artist"] else tr["title"],
                    }
        if not best_choice:
            break

        # Căn ranh giới mép trái/phải vào ranh giới câu ASR nếu chỉ chệch <= 2 từ (tránh lọt 1 từ thừa ở mối nối)
        lo_bound, hi_bound = unrepaired[best_choice["range_idx"]]
        a0, a1 = best_choice["abs_start"], best_choice["abs_end"]
        s_first = word_seg_idx[a0]
        seg0_start, _ = seg_bounds[s_first]
        if seg0_start >= lo_bound and (a0 - seg0_start) <= 2:
            a0 = seg0_start

        s_last = word_seg_idx[a1 - 1]
        _, seg1_end = seg_bounds[s_last]
        if seg1_end <= hi_bound and (seg1_end - a1) <= 2:
            a1 = seg1_end

        replacements.append((a0, a1, best_choice["excerpt_lines"], best_choice["track_label"]))
        # Cập nhật danh sách các khoảng chưa được phục hồi
        new_unrepaired: List[Tuple[int, int]] = []
        for idx, (u0, u1) in enumerate(unrepaired):
            if idx != best_choice["range_idx"]:
                new_unrepaired.append((u0, u1))
            else:
                if a0 - u0 >= 4:
                    new_unrepaired.append((u0, a0))
                if u1 - a1 >= 4:
                    new_unrepaired.append((a1, u1))
        unrepaired = new_unrepaired

    # Nếu vẫn còn đoạn chưa phục hồi (>= 10 từ) -> thử tra nhanh cụm ngắn từ chính đoạn ASR đó trên LRCLIB
    # (chạy kể cả khi `replacements` ban đầu rỗng do Shazam + tên file đều không khớp!)
    if unrepaired:
        extra_queries: List[str] = []
        for u0, u1 in unrepaired:
            if u1 - u0 < 10:
                continue
            by_seg_u: Dict[int, List[str]] = {}
            for wi in range(u0, u1):
                by_seg_u.setdefault(word_seg_idx[wi], []).append(flat_words[wi])
            for _, toks in sorted(by_seg_u.items()):
                if 2 <= len(toks) <= 5:
                    q_full = " ".join(toks)
                    if q_full not in extra_queries:
                        extra_queries.append(q_full)
                    if len(toks) >= 3:
                        q_short = " ".join(toks[:2])
                        if q_short not in extra_queries:
                            extra_queries.append(q_short)
                if len(extra_queries) >= 4:
                    break
        if extra_queries:
            extra_pool = fetch_reference_lyric_pool(extra_queries[:4], log_cb=lambda _: None)
            if extra_pool:
                for _ in range(2):
                    best_ex = None
                    for r_idx, (lo, hi) in enumerate(unrepaired):
                        if hi - lo < 8:
                            continue
                        sub_toks = flat_words[lo:hi]
                        for tr in extra_pool:
                            m = _smith_waterman_span(sub_toks, tr["lines"])
                            if not m:
                                continue
                            if best_ex is None or m["score"] > best_ex["score"]:
                                best_ex = {
                                    **m,
                                    "range_idx": r_idx,
                                    "abs_start": lo + m["asr_start"],
                                    "abs_end": lo + m["asr_end"],
                                    "track_label": f"{tr['title']} — {tr['artist']}" if tr["artist"] else tr["title"],
                                }
                    if not best_ex:
                        break
                    lo_b, hi_b = unrepaired[best_ex["range_idx"]]
                    a0, a1 = best_ex["abs_start"], best_ex["abs_end"]
                    s_f = word_seg_idx[a0]
                    if seg_bounds[s_f][0] >= lo_b and (a0 - seg_bounds[s_f][0]) <= 2:
                        a0 = seg_bounds[s_f][0]
                    s_l = word_seg_idx[a1 - 1]
                    if seg_bounds[s_l][1] <= hi_b and (seg_bounds[s_l][1] - a1) <= 2:
                        a1 = seg_bounds[s_l][1]
                    replacements.append((a0, a1, best_ex["excerpt_lines"], best_ex["track_label"]))
                    new_unr: List[Tuple[int, int]] = []
                    for idx, (u0, u1) in enumerate(unrepaired):
                        if idx != best_ex["range_idx"]:
                            new_unr.append((u0, u1))
                        else:
                            if a0 - u0 >= 4:
                                new_unr.append((u0, a0))
                            if u1 - a1 >= 4:
                                new_unr.append((a1, u1))
                    unrepaired = new_unr

    if not replacements:
        return None, [], 0.0

    replacements.sort(key=lambda x: x[0])
    repaired_word_cov = sum(hi - lo for lo, hi, _, _ in replacements)
    coverage_ratio = round(repaired_word_cov / float(total_words), 3)

    # Ghép kết quả theo đúng thứ tự thời gian: xen kẽ đoạn lời gốc chuẩn và các câu ASR chưa khớp
    final_lines: List[str] = []
    matched_tracks: List[str] = []
    cursor = 0

    def _append_asr_range(start_w: int, end_w: int) -> None:
        if end_w <= start_w:
            return
        by_seg: Dict[int, List[str]] = {}
        for wi in range(start_w, end_w):
            by_seg.setdefault(word_seg_idx[wi], []).append(flat_words[wi])
        for s_i in sorted(by_seg):
            final_lines.append(" ".join(by_seg[s_i]))

    for lo, hi, ref_lines, tr_lbl in replacements:
        _append_asr_range(cursor, lo)
        final_lines.extend(ref_lines)
        if tr_lbl not in matched_tracks:
            matched_tracks.append(tr_lbl)
        cursor = hi
    _append_asr_range(cursor, total_words)

    log_cb(
        f"Đã phục hồi {coverage_ratio * 100:.0f}% lời từ kho LRCLIB "
        f"({', '.join(matched_tracks)}) -> chuẩn bị khóa CTC 20ms."
    )
    return "\n".join(final_lines), matched_tracks, coverage_ratio
