#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bộ trích xuất & căn chỉnh thông minh cho bản Remix / Cắt khúc / Mashup nhiều bài:
  - Người dùng chỉ cần dán lời ĐẦY ĐỦ của 1 bài gốc (cho bản remix/cắt/đảo đoạn)
    hoặc dán lời ĐẦY ĐỦ của 2–3 bài gốc (cho bản mashup/mix nhiều bài).
  - Hệ thống dùng ASR chuyên lời hát tiếng Việt làm "bản đồ thời gian" (biết chính xác
    đoạn nào được hát, lặp mấy lần, cắt ngang ở đâu, đổi thứ tự ra sao), sau đó dùng
    Smith-Waterman ngữ âm đối chiếu vào kho lời người dùng cung cấp để trích đúng
    từng câu thực tế được hát theo đúng thứ tự, rồi khóa CTC 20ms theo từng cụm thời gian.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from .aligner import parse_lyrics_lines, strip_vietnamese
from .lyric_lookup import _clean_ref_lyrics_lines, _phonetic_skeleton

_SONG_DIVIDER_RE = re.compile(
    r"^\s*(?:[-=_*]{3,}(?:\s*[^\-=_*\r\n]{1,80}?\s*[-=_*]{3,})?|"
    r"\[(?:bài|bai|song|track|part)\s*\d*[^\]]*\]|"
    r"(?:bài|bai|song|track)\s*\d+\s*[:.\-].*)$",
    flags=re.IGNORECASE,
)


def has_multi_song_divider(lyrics_text: str) -> bool:
    """Kiểm tra người dùng có dùng dòng phân cách nhiều bài (---, ===, [Bài 2]...) hay không."""
    return any(_SONG_DIVIDER_RE.match(ln) for ln in lyrics_text.splitlines())


def should_auto_smart_mix(lyrics_text: str, duration_sec: float) -> Tuple[bool, str]:
    """
    Tự động phát hiện khi nào lời người dùng dán là kho lời đầy đủ cho bản cắt/remix/mashup:
      1. Có phân cách nhiều bài (---, ===, Bài 1 / Bài 2...).
      2. Mật độ từ dán vào vượt ngưỡng hát thực tế (> 5.2 từ/giây — VD dán lời full 4 phút cho clip 25s hoặc dán 2 bài cho mashup 57s).
    """
    if not lyrics_text.strip() or duration_sec <= 0:
        return False, ""
    if has_multi_song_divider(lyrics_text):
        return True, "phát hiện nhiều bài ngăn cách trong ô lời"
    words_in = parse_lyrics_lines(lyrics_text)
    wps = len(words_in) / max(1.0, duration_sec)
    if len(words_in) >= 40 and wps > 5.2:
        return True, f"lời dán ({len(words_in)} từ / {duration_sec:.0f}s = {wps:.1f} từ/s) dài hơn clip nhạc"
    return False, ""


def parse_user_reference_pool(lyrics_text: str) -> List[Dict[str, Any]]:
    """Tách văn bản người dùng dán (1 hoặc nhiều bài) thành kho lời chuẩn để đối chiếu."""
    blocks: List[Tuple[str, List[str]]] = []
    cur_title = "Bài 1"
    cur_lines: List[str] = []

    for raw_ln in lyrics_text.splitlines():
        if _SONG_DIVIDER_RE.match(raw_ln):
            if cur_lines:
                blocks.append((cur_title, cur_lines))
                cur_lines = []
            lbl = raw_ln.strip(" -=_*[]")
            cur_title = lbl if lbl else f"Bài {len(blocks) + 1}"
            continue
        cur_lines.append(raw_ln)

    if cur_lines:
        blocks.append((cur_title, cur_lines))

    pool: List[Dict[str, Any]] = []
    for idx, (title, raw_lines) in enumerate(blocks, start=1):
        cleaned = _clean_ref_lyrics_lines("\n".join(raw_lines))
        if cleaned:
            pool.append({"title": title or f"Bài {idx}", "artist": "", "lines": cleaned})
    return pool


def _sw_match_user_ref(
    asr_tokens: List[str],
    ref_lines: List[str],
    min_words: int = 5,
    min_avg_score: float = 0.72,
    min_match_ratio: float = 0.36,
) -> Optional[Dict[str, Any]]:
    """
    Smith-Waterman ngữ âm tối ưu riêng cho kho lời do chính người dùng cung cấp:
    chịu tốt rap nhanh & reverb nặng, đồng thời cắt chính xác mối nối giữa dòng của DJ.
    """
    ref_tokens: List[str] = []
    ref_line_ids: List[int] = []
    for li, ln in enumerate(ref_lines):
        for w in ln.split():
            ref_tokens.append(w)
            ref_line_ids.append(li)
    if len(asr_tokens) < min_words or len(ref_tokens) < min_words:
        return None

    asr_p = [_phonetic_skeleton(w) for w in asr_tokens]
    ref_p = [_phonetic_skeleton(w) for w in ref_tokens]
    n, m = len(asr_p), len(ref_p)

    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    BT = [[0] * (m + 1) for _ in range(n + 1)]
    # Đếm số bước trượt liên tiếp để CHẶN bắc cầu qua bài xen giữa trong mashup đổi bài nhanh (A -> B -> A)
    MISS = [[0] * (m + 1) for _ in range(n + 1)]
    max_consec_miss = 5
    best_score = 0.0
    best_pos = (0, 0)

    for i in range(1, n + 1):
        ap = asr_p[i - 1]
        h_prev = H[i - 1]
        h_cur = H[i]
        bt_cur = BT[i]
        m_prev = MISS[i - 1]
        m_cur = MISS[i]
        for j in range(1, m + 1):
            rp = ref_p[j - 1]
            if ap == rp:
                sim = 2.0
                is_hit = True
            else:
                ratio = difflib.SequenceMatcher(None, ap, rp).ratio()
                if ratio >= 0.52:
                    sim = 2.0 * ratio - 0.75
                    is_hit = ratio >= 0.62
                else:
                    sim = -1.25
                    is_hit = False

            d = h_prev[j - 1] + sim
            u = h_prev[j] - 1.15
            l = h_cur[j - 1] - 1.15

            if d >= u and d >= l and d > 0.0:
                cm = 0 if is_hit else (m_prev[j - 1] + 1)
                if cm > max_consec_miss:
                    h_cur[j] = 0.0
                    bt_cur[j] = 0
                    m_cur[j] = 0
                else:
                    h_cur[j] = d
                    bt_cur[j] = 1
                    m_cur[j] = cm
                    if d > best_score:
                        best_score = d
                        best_pos = (i, j)
            elif u >= l and u > 0.0:
                cm = m_prev[j] + 1
                if cm > max_consec_miss:
                    h_cur[j] = 0.0
                    bt_cur[j] = 0
                    m_cur[j] = 0
                else:
                    h_cur[j] = u
                    bt_cur[j] = 2
                    m_cur[j] = cm
            elif l > 0.0:
                cm = m_cur[j - 1] + 1
                if cm > max_consec_miss:
                    h_cur[j] = 0.0
                    bt_cur[j] = 0
                    m_cur[j] = 0
                else:
                    h_cur[j] = l
                    bt_cur[j] = 3
                    m_cur[j] = cm

    i, j = best_pos
    a_end, r_end = i, j
    exact_matches = 0
    matched_asr_offsets: List[int] = []
    while i > 0 and j > 0 and BT[i][j] != 0:
        b = BT[i][j]
        if b == 1:
            if asr_p[i - 1] == ref_p[j - 1]:
                exact_matches += 1
                matched_asr_offsets.append(i - 1)
            elif difflib.SequenceMatcher(None, asr_p[i - 1], ref_p[j - 1]).ratio() >= 0.65:
                matched_asr_offsets.append(i - 1)
            i -= 1
            j -= 1
        elif b == 2:
            i -= 1
        else:
            j -= 1
    a_start, r_start = i, j
    span_len = a_end - a_start
    if span_len < min_words or r_end <= r_start:
        return None

    avg_score = best_score / float(max(1, span_len))
    match_ratio = exact_matches / float(max(1, span_len))
    if avg_score < min_avg_score or match_ratio < min_match_ratio:
        return None

    first_ln = ref_line_ids[r_start]
    last_ln = ref_line_ids[r_end - 1]
    excerpt_lines = list(ref_lines[first_ln : last_ln + 1])

    # Xử lý điểm cắt giữa câu của DJ (nối ngang từ giữa dòng hoặc cắt cụt cuối dòng),
    # đồng thời giữ lại câu gốc đầy đủ để khôi phục nếu ngay trước/sau có từ ASR bị Whisper nghe lệch trong cùng hơi hát!
    first_ln_full = excerpt_lines[0]
    first_ln_toks = first_ln_full.split()
    first_ln_pos = sum(1 for k in range(r_start) if ref_line_ids[k] == first_ln)
    head_trimmed = False
    if first_ln_pos >= 3 and first_ln_pos < len(first_ln_toks):
        trimmed = first_ln_toks[first_ln_pos:]
        if trimmed:
            trimmed[0] = trimmed[0][0].upper() + trimmed[0][1:]
            excerpt_lines[0] = " ".join(trimmed)
            head_trimmed = True
    elif len(first_ln_toks) >= 4 and (len(first_ln_toks) - first_ln_pos) <= 1 and len(excerpt_lines) > 1:
        excerpt_lines.pop(0)

    last_ln_full = excerpt_lines[-1]
    last_ln_toks = last_ln_full.split()
    last_ln_used = sum(1 for k in range(r_start, r_end) if ref_line_ids[k] == last_ln)
    last_ln_missing = len(last_ln_toks) - last_ln_used
    tail_trimmed = False
    if last_ln_missing >= 3 and last_ln_used >= 2:
        excerpt_lines[-1] = " ".join(last_ln_toks[:last_ln_used])
        tail_trimmed = True
    elif len(last_ln_toks) >= 4 and last_ln_used <= 1 and len(excerpt_lines) > 1:
        excerpt_lines.pop()

    return {
        "asr_start": a_start,
        "asr_end": a_end,
        "score": round(best_score, 2),
        "avg_score": round(avg_score, 3),
        "match_ratio": round(match_ratio, 3),
        "matched_offsets": sorted(matched_asr_offsets),
        "excerpt_lines": excerpt_lines,
        "head_trimmed": head_trimmed,
        "first_ln_full": first_ln_full,
        "first_ln_pos": first_ln_pos,
        "tail_trimmed": tail_trimmed,
        "last_ln_full": last_ln_full,
        "last_ln_missing": last_ln_missing,
    }


def _best_line_anchor_in_gap(
    gap_p: List[str],
    line_p: List[str],
) -> Optional[Tuple[float, int, int, List[int]]]:
    """
    Tìm vị trí khớp cục bộ tốt nhất của 1 câu lời chuẩn (line_p) bên trong đoạn ASR (gap_p)
    theo thứ tự đơn điệu, chịu được từ bị Whisper nghe sai chen giữa.
    Trả về (score, asr_start, asr_end, matched_offsets) hoặc None.
    """
    n, m = len(gap_p), len(line_p)
    if n < 2 or m < 2:
        return None

    # Khớp chuỗi con chung có trọng số ngữ âm trong cửa sổ trượt gọn quanh độ dài câu
    win = min(n, max(m + 4, int(m * 1.5)))
    best: Optional[Tuple[float, int, int, List[int]]] = None

    # Precompute danh sách vị trí khớp tiềm năng để bỏ qua cực nhanh các câu không liên quan
    line_set = set(line_p)
    rough_hits = sum(1 for ap in gap_p if ap in line_set)
    if rough_hits < 2:
        return None

    for s0 in range(0, max(1, n - 1)):
        s1 = min(n, s0 + win)
        sub = gap_p[s0:s1]
        # DP LCS có trọng số (exact=1.0, fuzzy>=0.72=0.65)
        sn = len(sub)
        dp = [[0.0] * (m + 1) for _ in range(sn + 1)]
        bt = [[0] * (m + 1) for _ in range(sn + 1)]
        for i in range(1, sn + 1):
            ap = sub[i - 1]
            dp_prev = dp[i - 1]
            dp_cur = dp[i]
            bt_cur = bt[i]
            for j in range(1, m + 1):
                rp = line_p[j - 1]
                w_sim = 1.0 if ap == rp else (
                    0.65 if difflib.SequenceMatcher(None, ap, rp).ratio() >= 0.72 else 0.0
                )
                v_diag = dp_prev[j - 1] + w_sim
                v_up = dp_prev[j]
                v_left = dp_cur[j - 1]
                if w_sim > 0.0 and v_diag >= v_up and v_diag >= v_left:
                    dp_cur[j] = v_diag
                    bt_cur[j] = 1
                elif v_up >= v_left:
                    dp_cur[j] = v_up
                    bt_cur[j] = 2
                else:
                    dp_cur[j] = v_left
                    bt_cur[j] = 3

        sc = dp[sn][m]
        if best is not None and sc <= best[0]:
            continue
        min_need = 1.9 if m <= 3 else 2.6
        if sc < min_need or (sc / float(m)) < (0.62 if m <= 3 else 0.34):
            continue

        # Truy ngược lấy đúng biên [first_hit, last_hit + 1]
        ii, jj = sn, m
        hits_idx: List[int] = []
        while ii > 0 and jj > 0:
            b = bt[ii][jj]
            if b == 1:
                hits_idx.append(s0 + ii - 1)
                ii -= 1
                jj -= 1
            elif b == 2:
                ii -= 1
            else:
                jj -= 1
        if len(hits_idx) < 2:
            continue
        hits_idx.reverse()
        # Không cho 2 từ khớp trong cùng 1 câu trải rộng quá xa (> max(m + 5, 14) từ ASR)
        if (hits_idx[-1] - hits_idx[0] + 1) > max(m + 5, 14):
            continue
        best = (sc, hits_idx[0], hits_idx[-1] + 1, hits_idx)

    return best


def _rescue_gap_with_user_ref(
    gap_tokens: List[str],
    gap_duration: float,
    ref_lines: List[str],
) -> Optional[Dict[str, Any]]:
    """
    Tầng 2 (Multi-Anchor Gap Rescue): Khi Whisper nghe sai vài câu giữa đoạn hát reverb/mashup
    làm Smith-Waterman chặt bị gãy, ta tìm chuỗi các câu neo (anchor lines) theo đúng thứ tự
    tăng dần trong kho lời chuẩn người dùng dán rồi bắc cầu lấy nguyên đoạn lời chuẩn sạch,
    loại bỏ tình trạng rơi về Whisper 'đoán từ' khi lời chuẩn đã có sẵn!
    """
    if len(gap_tokens) < 4 or not ref_lines:
        return None

    gap_p = [_phonetic_skeleton(w) for w in gap_tokens]
    anchors: List[Dict[str, Any]] = []
    for li, ln in enumerate(ref_lines):
        toks = ln.split()
        if len(toks) < 2:
            continue
        lp = [_phonetic_skeleton(w) for w in toks]
        hit = _best_line_anchor_in_gap(gap_p, lp)
        if hit:
            sc, a0, a1, offs = hit
            anchors.append({
                "line_idx": li,
                "score": sc,
                "ratio": sc / float(len(lp)),
                "asr_start": a0,
                "asr_end": a1,
                "mid": 0.5 * (a0 + a1),
                "offsets": offs,
            })

    if not anchors:
        return None

    # Tìm chuỗi câu neo đơn điệu (line_idx tăng dần & asr_mid tăng dần) có tổng điểm cao nhất
    max_line_span = max(10, int(max(1.0, gap_duration) / 2.0) + 4)
    k = len(anchors)
    best_chain_choice: Optional[Dict[str, Any]] = None

    # DP chọn chuỗi neo kết thúc tại mỗi anchor (k nhỏ ~ vài chục nên cực nhanh)
    dp_val = [a["score"] for a in anchors]
    dp_prev = [-1] * k
    dp_cnt = [1] * k
    dp_first_li = [a["line_idx"] for a in anchors]

    for i in range(k):
        ai = anchors[i]
        for p in range(i):
            ap = anchors[p]
            if ap["line_idx"] >= ai["line_idx"]:
                continue
            if (ai["line_idx"] - dp_first_li[p]) > max_line_span:
                continue
            # Cho phép chồng nhẹ <= 1 từ ở mép câu ASR nhưng thứ tự chung phải tăng dần
            if ai["asr_start"] < ap["asr_end"] - 1 or ai["mid"] <= ap["mid"]:
                continue
            skipped = ai["line_idx"] - ap["line_idx"] - 1
            if skipped > 5:
                continue
            cand = dp_val[p] + ai["score"] - 0.35 * skipped
            if cand > dp_val[i]:
                dp_val[i] = cand
                dp_prev[i] = p
                dp_cnt[i] = dp_cnt[p] + 1
                dp_first_li[i] = dp_first_li[p]

    for end_i in range(k):
        chain: List[Dict[str, Any]] = []
        cur = end_i
        while cur != -1:
            chain.append(anchors[cur])
            cur = dp_prev[cur]
        chain.reverse()

        li_first = chain[0]["line_idx"]
        li_last = chain[-1]["line_idx"]
        spanned_lines = li_last - li_first + 1
        total_hits = sum(c["score"] for c in chain)
        net_score = dp_val[end_i]

        # Ngưỡng chống ghép nhầm trên đoạn thực sự KHÔNG có trong lời (VD drop DJ tiếng Anh):
        #  - Chuỗi >= 2 câu neo: tổng >= 5.5 từ khớp, điểm ròng >= 4.5, TB >= 1.0 từ khớp / câu phủ
        #  - 1 câu neo đơn lẻ: chỉ nhận nếu đoạn gap ngắn và khớp >= 3.0 từ (>= 60% câu chuẩn)
        if len(chain) >= 2:
            if total_hits < 5.5 or net_score < 4.5 or (total_hits / float(spanned_lines)) < 0.95:
                continue
        else:
            c0 = chain[0]
            if c0["score"] < 3.0 or c0["ratio"] < 0.60:
                continue

        excerpt = list(ref_lines[li_first : li_last + 1])
        verse_words = sum(len(ln.split()) for ln in excerpt)
        # Kiểm tra tốc độ hát hợp lý để không nhét 100 từ vào khoảng trống 5 giây
        if gap_duration >= 1.5:
            wps = verse_words / float(gap_duration)
            if wps < 0.35 or wps > 6.8:
                continue

        a_start = chain[0]["asr_start"]
        a_end = chain[-1]["asr_end"]
        # Nếu gần sát 2 mép gap (chỉ lệch <= 3 từ), mở rộng ôm trọn cả gap để không rơi rác ASR ở đầu/đuôi
        if a_start <= 3:
            a_start = 0
        if len(gap_tokens) - a_end <= 3:
            a_end = len(gap_tokens)

        matched_offs = sorted({off for c in chain for off in c["offsets"]})
        if best_chain_choice is None or net_score > best_chain_choice["score"]:
            best_chain_choice = {
                "asr_start": a_start,
                "asr_end": a_end,
                "score": round(net_score, 2),
                "avg_score": round(total_hits / float(max(1, a_end - a_start)), 3),
                "match_ratio": round(total_hits / float(max(1, verse_words)), 3),
                "matched_offsets": matched_offs,
                "excerpt_lines": excerpt,
                "anchor_count": len(chain),
            }

    return best_chain_choice


def extract_sung_mix_blocks(
    asr_segments: List[Dict[str, Any]],
    user_lyrics_text: str,
    log_cb: Callable[[str], None] = print,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Đối chiếu bản đồ thời gian ASR với kho lời đầy đủ người dùng dán (1 bài remix hoặc 2+ bài mashup).
    Trả về:
      - blocks: danh sách khối theo đúng thứ tự thời gian [{'start', 'end', 'lines', 'source', 'matched'}]
      - stats: thống kê độ phủ, số bài/đoạn đã khớp, số từ trích xuất.
    """
    ref_pool = parse_user_reference_pool(user_lyrics_text)
    if not asr_segments or not ref_pool:
        return [], {"coverage": 0.0, "matched_blocks": 0, "pool_tracks": len(ref_pool)}

    flat_words: List[Dict[str, Any]] = []
    word_seg_idx: List[int] = []
    seg_bounds: List[Tuple[int, int]] = []

    for s_idx, seg in enumerate(asr_segments):
        s_start = len(flat_words)
        for w in seg.get("words", []):
            txt = str(w.get("text", "")).strip()
            if txt:
                flat_words.append(w)
                word_seg_idx.append(s_idx)
        seg_bounds.append((s_start, len(flat_words)))

    total_asr = len(flat_words)
    if total_asr < 5:
        return [], {"coverage": 0.0, "matched_blocks": 0, "pool_tracks": len(ref_pool)}

    flat_texts = [str(w["text"]) for w in flat_words]
    unrepaired: List[Tuple[int, int]] = [(0, total_asr)]
    # (lo, hi, lines, track_label, avg_score, matched_abs_set)
    replacements: List[Tuple[int, int, List[str], str, float, set[int]]] = []

    # Cho phép tối đa 40 vòng (tự dừng ngay khi hết đoạn khớp) để hỗ trợ nonstop mashup 5-10+ bài
    for _ in range(40):
        best_choice = None
        for r_idx, (lo, hi) in enumerate(unrepaired):
            if hi - lo < 5:
                continue
            sub_toks = flat_texts[lo:hi]
            for tr in ref_pool:
                m = _sw_match_user_ref(sub_toks, tr["lines"])
                if not m:
                    continue
                if best_choice is None or m["score"] > best_choice["score"]:
                    best_choice = {
                        **m,
                        "range_idx": r_idx,
                        "abs_start": lo + m["asr_start"],
                        "abs_end": lo + m["asr_end"],
                        "abs_matched": {lo + off for off in m.get("matched_offsets", [])},
                        "track_label": tr["title"],
                    }
        if not best_choice:
            break

        lo_b, hi_b = unrepaired[best_choice["range_idx"]]
        a0, a1 = best_choice["abs_start"], best_choice["abs_end"]
        ex_lines = list(best_choice["excerpt_lines"])

        # Nếu đầu dòng bị cắt vì Whisper nghe lệch vài từ mở đầu trong CÙNG hơi hát (liền mạch <= 0.9s),
        # khôi phục trọn vẹn câu gốc và gom các từ ASR lệch đó vào chung đoạn thay vì cắt cụt câu!
        if best_choice.get("head_trimmed") and a0 > lo_b:
            max_back = min(a0 - lo_b, int(best_choice.get("first_ln_pos", 3)) + 2)
            walk = a0
            while walk > a0 - max_back:
                gap_prev = float(flat_words[walk]["start"]) - float(flat_words[walk - 1]["end"])
                if gap_prev > 0.95:
                    break
                walk -= 1
            if (a0 - walk) >= 2:
                ex_lines[0] = best_choice["first_ln_full"]
                a0 = walk

        # Tương tự ở cuối dòng: nếu ngay sau a1 còn từ ASR liên tục (<= 0.95s) chưa khớp, khôi phục đủ đuôi câu!
        if best_choice.get("tail_trimmed") and a1 < hi_b:
            max_fwd = min(hi_b - a1, int(best_choice.get("last_ln_missing", 3)) + 2)
            walk = a1
            while walk < a1 + max_fwd:
                gap_nxt = float(flat_words[walk]["start"]) - float(flat_words[walk - 1]["end"])
                if gap_nxt > 0.95:
                    break
                walk += 1
            if (walk - a1) >= 2:
                ex_lines[-1] = best_choice["last_ln_full"]
                a1 = walk

        # Căn ranh giới vào câu ASR gần nhất nếu chỉ chênh <= 2 từ để tránh rơi từ thừa ở mép nối
        s_first = word_seg_idx[a0]
        if seg_bounds[s_first][0] >= lo_b and (a0 - seg_bounds[s_first][0]) <= 2:
            a0 = seg_bounds[s_first][0]
        s_last = word_seg_idx[a1 - 1]
        if seg_bounds[s_last][1] <= hi_b and (seg_bounds[s_last][1] - a1) <= 2:
            a1 = seg_bounds[s_last][1]

        replacements.append((
            a0, a1, ex_lines, best_choice["track_label"],
            float(best_choice["avg_score"]), best_choice["abs_matched"],
        ))
        new_unr: List[Tuple[int, int]] = []
        for idx, (u0, u1) in enumerate(unrepaired):
            if idx != best_choice["range_idx"]:
                new_unr.append((u0, u1))
            else:
                if a0 - u0 >= 4:
                    new_unr.append((u0, a0))
                if u1 - a1 >= 4:
                    new_unr.append((a1, u1))
        unrepaired = new_unr

    # TẦNG 2 (Multi-Anchor Gap Rescue): Với các khoảng trống còn sót chưa khớp ở Tầng 1
    # (thường do Whisper nghe lệch 1–2 câu giữa đoạn reverb/mashup làm Smith-Waterman chặt bị gãy),
    # bắc cầu qua các câu neo để khôi phục 100% lời chuẩn người dùng đã cung cấp thay vì để AI đoán từ!
    rescued_blocks = 0
    for _ in range(15):
        best_rescue = None
        for r_idx, (lo, hi) in enumerate(unrepaired):
            if hi - lo < 4:
                continue
            sub_toks = flat_texts[lo:hi]
            gap_dur = max(0.2, float(flat_words[hi - 1]["end"]) - float(flat_words[lo]["start"]))
            for tr in ref_pool:
                m = _rescue_gap_with_user_ref(sub_toks, gap_dur, tr["lines"])
                if not m:
                    continue
                if best_rescue is None or m["score"] > best_rescue["score"]:
                    best_rescue = {
                        **m,
                        "range_idx": r_idx,
                        "abs_start": lo + m["asr_start"],
                        "abs_end": lo + m["asr_end"],
                        "abs_matched": {lo + off for off in m.get("matched_offsets", [])},
                        "track_label": tr["title"],
                    }
        if not best_rescue:
            break

        lo_b, hi_b = unrepaired[best_rescue["range_idx"]]
        a0, a1 = best_rescue["abs_start"], best_rescue["abs_end"]
        s_first = word_seg_idx[a0]
        if seg_bounds[s_first][0] >= lo_b and (a0 - seg_bounds[s_first][0]) <= 2:
            a0 = seg_bounds[s_first][0]
        s_last = word_seg_idx[a1 - 1]
        if seg_bounds[s_last][1] <= hi_b and (seg_bounds[s_last][1] - a1) <= 2:
            a1 = seg_bounds[s_last][1]

        replacements.append((
            a0, a1, best_rescue["excerpt_lines"], best_rescue["track_label"],
            float(best_rescue["avg_score"]), best_rescue["abs_matched"],
        ))
        rescued_blocks += 1
        new_unr = []
        for idx, (u0, u1) in enumerate(unrepaired):
            if idx != best_rescue["range_idx"]:
                new_unr.append((u0, u1))
            else:
                if a0 - u0 >= 4:
                    new_unr.append((u0, a0))
                if u1 - a1 >= 4:
                    new_unr.append((a1, u1))
        unrepaired = new_unr

    if not replacements:
        return [], {"coverage": 0.0, "matched_blocks": 0, "pool_tracks": len(ref_pool)}

    replacements.sort(key=lambda x: x[0])
    covered_words = sum(hi - lo for lo, hi, _, _, _, _ in replacements)
    coverage = round(covered_words / float(total_asr), 3)

    blocks: List[Dict[str, Any]] = []
    matched_titles: List[str] = []

    def _maybe_append_asr_gap(g0: int, g1: int, is_edge: bool) -> None:
        if g1 <= g0:
            return
        span_w = flat_words[g0:g1]
        t0 = float(span_w[0]["start"])
        t1 = float(span_w[-1]["end"])
        span_dur = max(0.0, t1 - t0)
        avg_c = sum(float(w.get("confidence", 0.5)) for w in span_w) / float(len(span_w))
        if is_edge and coverage >= 0.75 and len(span_w) <= 8 and (span_dur < 1.25 or avg_c < 0.58):
            return
        by_seg: Dict[int, List[str]] = {}
        for wi in range(g0, g1):
            by_seg.setdefault(word_seg_idx[wi], []).append(flat_texts[wi])
        gap_lines = [" ".join(by_seg[k]) for k in sorted(by_seg)]
        blocks.append({"start": t0, "end": t1, "lines": gap_lines, "source": "ai_asr_gap", "matched": False, "track": 1})

    cursor = 0
    overlap_blocks_count = 0
    for idx, (lo, hi, ref_lines, tr_lbl, avg_sc, abs_matched) in enumerate(replacements):
        _maybe_append_asr_gap(cursor, lo, is_edge=(idx == 0))
        t0 = float(flat_words[lo]["start"])
        t1 = float(flat_words[hi - 1]["end"])
        blocks.append({"start": t0, "end": t1, "lines": ref_lines, "source": tr_lbl, "matched": True, "track": 1})
        if tr_lbl not in matched_titles:
            matched_titles.append(tr_lbl)

        # PHÁT HIỆN CHỒNG LỜI TỰ ĐỘNG (Cách 1 — Residual trong cùng đoạn):
        if len(ref_pool) >= 2 and (hi - lo) >= 8:
            residual_idx = [wi for wi in range(lo, hi) if wi not in abs_matched]
            if len(residual_idx) >= 5:
                res_toks = [flat_texts[wi] for wi in residual_idx]
                best_ov = None
                for tr2 in ref_pool:
                    if tr2["title"] == tr_lbl:
                        continue
                    m2 = _sw_match_user_ref(res_toks, tr2["lines"], min_words=5, min_avg_score=0.82, min_match_ratio=0.45)
                    if m2 and (best_ov is None or m2["score"] > best_ov["score"]):
                        best_ov = {**m2, "track_label": tr2["title"]}
                if best_ov:
                    ov_lo = residual_idx[best_ov["asr_start"]]
                    ov_hi = residual_idx[best_ov["asr_end"] - 1]
                    blocks.append({
                        "start": float(flat_words[ov_lo]["start"]),
                        "end": float(flat_words[ov_hi]["end"]),
                        "lines": best_ov["excerpt_lines"],
                        "source": best_ov["track_label"],
                        "matched": True,
                        "track": 2,
                    })
                    overlap_blocks_count += 1
                    if best_ov["track_label"] not in matched_titles:
                        matched_titles.append(best_ov["track_label"])
        cursor = hi
    _maybe_append_asr_gap(cursor, total_asr, is_edge=True)

    # PHÁT HIỆN CHỒNG LỜI TỰ ĐỘNG (Cách 2 — Đan xen ping-pong nhanh A -> B -> A trong <= 5 giây):
    # Khi 2 giọng hát chồng nhau thật sự, Whisper thường nhảy qua lại giữa Bài A và Bài B mỗi 1–4s.
    # Ta gộp Bài A lên lớp 1 liên tục và đưa Bài B sang lớp 2 chạy ĐỒNG THỜI trên cùng khung giờ!
    if len(ref_pool) >= 2 and len(blocks) >= 3:
        promoted: List[Dict[str, Any]] = []
        i = 0
        while i < len(blocks):
            b0 = blocks[i]
            if (
                i + 2 < len(blocks)
                and b0.get("matched") and b0.get("track") == 1
                and blocks[i + 1].get("matched") and blocks[i + 1].get("track") == 1
                and blocks[i + 2].get("matched") and blocks[i + 2].get("track") == 1
                and b0["source"] != blocks[i + 1]["source"]
                and b0["source"] == blocks[i + 2]["source"]
                and (b0["end"] - b0["start"]) <= 5.0
                and (blocks[i + 1]["end"] - blocks[i + 1]["start"]) <= 5.0
            ):
                src_a = b0["source"]
                src_b = blocks[i + 1]["source"]
                a_lines: List[str] = []
                b_lines: List[str] = []
                win_start = b0["start"]
                win_end = b0["end"]
                j = i
                while (
                    j < len(blocks)
                    and blocks[j].get("matched")
                    and blocks[j].get("track") == 1
                    and blocks[j]["source"] in (src_a, src_b)
                    and (blocks[j]["end"] - blocks[j]["start"]) <= 5.0
                ):
                    if blocks[j]["source"] == src_a:
                        a_lines.extend(blocks[j]["lines"])
                    else:
                        b_lines.extend(blocks[j]["lines"])
                    win_end = max(win_end, blocks[j]["end"])
                    j += 1
                promoted.append({"start": win_start, "end": win_end, "lines": a_lines, "source": src_a, "matched": True, "track": 1})
                promoted.append({"start": win_start, "end": win_end, "lines": b_lines, "source": src_b, "matched": True, "track": 2})
                overlap_blocks_count += 1
                i = j
            else:
                promoted.append(b0)
                i += 1
        blocks = promoted

    total_out_words = sum(len(ln.split()) for b in blocks for ln in b["lines"])
    log_cb(
        f"Smart Remix/Mashup: đã trích {len(replacements)} đoạn chính"
        + (f" (gồm {rescued_blocks} đoạn phục hồi theo câu neo)" if rescued_blocks else "")
        + (f" + {overlap_blocks_count} đoạn chồng lời lớp 2" if overlap_blocks_count else "")
        + f" ({coverage * 100:.0f}% bản hát, {total_out_words} từ)."
    )
    return blocks, {
        "coverage": coverage,
        "matched_blocks": len(replacements),
        "overlap_blocks": overlap_blocks_count,
        "pool_tracks": len(ref_pool),
        "matched_titles": matched_titles,
        "total_words": total_out_words,
    }


def align_mix_blocks_with_ctc(
    aligner: Any,
    vocal_samples: Any,
    sr: int,
    duration: float,
    blocks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Khóa CTC 20ms ĐỘC LẬP cho từng lớp giọng (track 1 & track 2) trên cùng 1 lượt tính emission GPU:
      - Track 1 (giọng chính) & Track 2 (giọng chồng khi mix) cùng căn trên khung thời gian thực tế,
        không đẩy nhau và cùng hiện đồng thời khi phát nhạc!
    """
    if not blocks:
        return []

    full_em, sec_per_frame = aligner.compute_emissions(vocal_samples, sr=sr)
    total_frames = full_em.shape[0]
    aligned_all: List[Dict[str, Any]] = []
    word_id = 0
    line_no = 0
    pad_sec = 0.75

    tracks_present = sorted({int(b.get("track", 1)) for b in blocks})
    for tr_no in tracks_present:
        tr_blocks = sorted([b for b in blocks if int(b.get("track", 1)) == tr_no], key=lambda x: x["start"])
        merged_spans: List[Dict[str, Any]] = []
        for blk in tr_blocks:
            same_src = merged_spans and merged_spans[-1].get("source") == blk.get("source")
            if merged_spans and (blk["start"] - merged_spans[-1]["end"]) < 2.2 and (tr_no == 1 or same_src):
                merged_spans[-1]["end"] = max(merged_spans[-1]["end"], blk["end"])
                merged_spans[-1]["lines"].extend((ln, blk.get("source", "")) for ln in blk["lines"])
            else:
                merged_spans.append({
                    "start": blk["start"],
                    "end": blk["end"],
                    "source": blk.get("source", ""),
                    "lines": [(ln, blk.get("source", "")) for ln in blk["lines"]],
                })

        for idx, sp in enumerate(merged_spans):
            prev_end = merged_spans[idx - 1]["end"] if idx > 0 else 0.0
            next_start = merged_spans[idx + 1]["start"] if idx + 1 < len(merged_spans) else duration
            s0 = max(prev_end, max(0.0, sp["start"] - pad_sec))
            s1 = min(next_start, min(duration, sp["end"] + pad_sec))
            if s1 - s0 < 0.25:
                s0 = max(0.0, sp["start"] - 0.3)
                s1 = min(duration, sp["end"] + 0.3)

            span_words: List[Dict[str, Any]] = []
            for ln_txt, ln_src in sp["lines"]:
                parsed = parse_lyrics_lines(ln_txt)
                if not parsed:
                    continue
                line_no += 1
                for pw in parsed:
                    word_id += 1
                    pw["id"] = word_id
                    pw["line"] = line_no
                    pw["track"] = tr_no
                    if ln_src and ln_src != "ai_asr_gap":
                        pw["source"] = ln_src
                    span_words.append(pw)

            if not span_words:
                continue
            f0 = max(0, min(total_frames - 1, int(s0 / sec_per_frame)))
            f1 = max(f0 + 1, min(total_frames, int(s1 / sec_per_frame) + 1))
            seg_samples = vocal_samples[int(s0 * sr) : int(s1 * sr)]
            aligned_span = aligner.align_words(
                seg_samples,
                span_words,
                sr=sr,
                time_offset=f0 * sec_per_frame,
                precomputed_emissions=(full_em[f0:f1], sec_per_frame),
            )
            aligned_all.extend(aligned_span)

    return aligned_all
