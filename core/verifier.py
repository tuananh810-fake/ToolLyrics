#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cổng Verification tự động (6 tiêu chí) chạy ngay sau khi khớp từng từ
và TRƯỚC khi cho phép người dùng tải file output.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np

from .audio import compute_rms_envelope

_LRC_LEAK_RE = re.compile(r"[\[<]\d{1,3}:\d{2}")


def verify_alignment(
    words: List[Dict[str, Any]],
    duration: float,
    vocal_samples: Optional[np.ndarray] = None,
    sr: int = 16000,
    expected_word_count: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Kiểm định chất lượng file lời từng từ theo 6 tiêu chí khách quan:
      1. Tính toàn vẹn từ vựng (không rỗng, không lọt thẻ LRC, khớp số từ gốc nếu có)
      2. Tính đơn điệu & không chồng lấn mốc thời gian (0 <= start < end <= duration)
      3. Độ hợp lý nhịp hát (phát hiện lỗi dồn chữ < 40ms/từ hoặc kéo bất thường)
      4. Độ khớp năng lượng giọng hát thực tế (Vocal RMS Alignment)
      5. Điểm tin cậy AI trung bình (Confidence)
      6. Danh sách từ bị gắn cờ cần nghe kiểm tra lại trước khi tải
    """
    checks: List[Dict[str, Any]] = []
    flagged_ids: List[int] = []
    total = len(words)

    if total == 0:
        return {
            "status": "FAIL",
            "score": 0,
            "can_download": False,
            "summary": "Không tạo được từ nào — kiểm tra lại file âm thanh hoặc lời bài hát.",
            "stats": {"total_words": 0, "avg_confidence": 0.0, "vocal_match_pct": 0.0, "flagged_count": 0},
            "checks": [
                {"id": "coverage", "label": "Đầy đủ từ vựng", "status": "FAIL", "detail": "0 từ được tạo."}
            ],
            "flagged_word_ids": [],
        }

    # 1) Kiểm tra toàn vẹn từ vựng & rò rỉ thẻ LRC
    leaked = [w["id"] for w in words if _LRC_LEAK_RE.search(str(w.get("text", "")))]
    empty_w = [w["id"] for w in words if not str(w.get("text", "")).strip()]
    count_ok = expected_word_count is None or total == expected_word_count
    if leaked or empty_w or not count_ok:
        c1_status = "FAIL" if (empty_w or not count_ok) else "WARN"
        c1_detail = f"{total} từ" + (f" (kỳ vọng {expected_word_count})" if not count_ok else "") + (f", lọt {len(leaked)} thẻ LRC" if leaked else "")
    else:
        c1_status = "PASS"
        c1_detail = f"{total}/{expected_word_count or total} từ sạch, không lọt ký tự thời gian."
    checks.append({"id": "coverage", "label": "Toàn vẹn từ vựng", "status": c1_status, "detail": c1_detail})

    # 2) Kiểm tra thứ tự đơn điệu & không chồng lấn ĐỘC LẬP trên từng lớp giọng (hỗ trợ chồng lời track 1 + track 2)
    order_errors = 0
    bound_errors = 0
    by_track: Dict[int, List[Dict[str, Any]]] = {}
    for w in words:
        by_track.setdefault(int(w.get("track", 1)), []).append(w)

    for tr_words in by_track.values():
        for i, w in enumerate(tr_words):
            s, e = float(w["start"]), float(w["end"])
            if s < -0.001 or e <= s or (duration > 0 and e > duration + 0.15):
                bound_errors += 1
                flagged_ids.append(w["id"])
            if i > 0 and s < float(tr_words[i - 1]["end"]) - 0.005:
                order_errors += 1
                flagged_ids.append(w["id"])

    track2_count = sum(len(ws) for tr, ws in by_track.items() if tr > 1)
    if order_errors == 0 and bound_errors == 0:
        c2_status = "PASS"
        c2_detail = (
            f"100% tăng dần theo từng lớp giọng (có {track2_count} từ chồng lời lớp 2)."
            if track2_count > 0
            else "100% mốc thời gian tăng dần, không chồng lấn, đúng thời lượng bài."
        )
    else:
        c2_status = "FAIL" if (order_errors + bound_errors) > max(3, total * 0.05) else "WARN"
        c2_detail = f"Phát hiện {order_errors} chỗ chồng lấn cùng lớp, {bound_errors} chỗ vượt biên."
    checks.append({"id": "monotonicity", "label": "Thứ tự & không chồng lấn", "status": c2_status, "detail": c2_detail})

    # 3) Kiểm tra nhịp hát & chống dồn chữ (bắt lỗi model collapse kiểu 0.00s -> 0.47s)
    durs = [max(0.0, float(w["end"]) - float(w["start"])) for w in words]
    crammed = [w["id"] for w, d in zip(words, durs) if d < 0.045]
    stretched = [w["id"] for w, d in zip(words, durs) if d > 4.5]
    span = float(words[-1]["end"]) - float(words[0]["start"])
    span_ratio = span / max(1.0, duration)
    crammed_pct = (len(crammed) / total) * 100.0

    if crammed_pct > 25.0 or (total >= 20 and span_ratio < 0.15):
        c3_status = "FAIL"
        c3_detail = f"Nghi lỗi dồn chữ ({len(crammed)} từ <45ms, vùng phủ chỉ {span_ratio*100:.0f}% bài)."
    elif crammed_pct > 8.0 or len(stretched) > 3:
        c3_status = "WARN"
        c3_detail = f"{len(crammed)} từ quá ngắn (<45ms), {len(stretched)} từ kéo >4.5s (phủ {span_ratio*100:.0f}% bài)."
    else:
        c3_status = "PASS"
        c3_detail = f"Nhịp phân bố tự nhiên (phủ {span_ratio*100:.0f}% bài, TB {sum(durs)/total*1000:.0f}ms/từ)."
    checks.append({"id": "pacing", "label": "Độ hợp lý nhịp hát", "status": c3_status, "detail": c3_detail})
    flagged_ids.extend(crammed[:25])
    flagged_ids.extend(stretched[:10])

    # 4) Độ khớp năng lượng giọng hát thực tế (Vocal RMS)
    vocal_match_pct = 100.0
    silent_words: List[int] = []
    if vocal_samples is not None and len(vocal_samples) > 1600:
        rms, hop_sec = compute_rms_envelope(vocal_samples, sr=sr, hop_ms=10)
        p90 = float(np.percentile(rms, 90)) if len(rms) else 1.0
        active_thresh = max(float(np.percentile(rms, 15)) * 1.5, p90 * 0.06)
        for w in words:
            i0 = max(0, min(len(rms) - 1, int(float(w["start"]) / hop_sec)))
            i1 = max(i0 + 1, min(len(rms), int(float(w["end"]) / hop_sec) + 1))
            if float(np.max(rms[i0:i1])) < active_thresh:
                silent_words.append(w["id"])
        vocal_match_pct = round((1.0 - len(silent_words) / total) * 100.0, 1)
    else:
        silent_words = [w["id"] for w in words if float(w.get("vocal_rms", 0.5)) < 0.04]
        vocal_match_pct = round((1.0 - len(silent_words) / total) * 100.0, 1)

    if vocal_match_pct >= 85.0:
        c4_status = "PASS"
        c4_detail = f"{vocal_match_pct:.1f}% từ nằm đúng vùng có sóng giọng hát."
    elif vocal_match_pct >= 65.0:
        c4_status = "WARN"
        c4_detail = f"{vocal_match_pct:.1f}% khớp giọng ({len(silent_words)} từ rơi vào vùng giọng nhỏ)."
    else:
        c4_status = "FAIL"
        c4_detail = f"Chỉ {vocal_match_pct:.1f}% khớp sóng giọng — dấu hiệu lệch nhịp nặng."
    checks.append({"id": "vocal_energy", "label": "Khớp sóng giọng hát", "status": c4_status, "detail": c4_detail})
    flagged_ids.extend(silent_words[:30])

    # 5) Độ tin cậy CTC / ASR
    confs = [float(w.get("confidence", 0.5)) for w in words]
    avg_conf = round(sum(confs) / total, 3)
    low_conf = [w["id"] for w, c in zip(words, confs) if c < 0.35]
    low_pct = (len(low_conf) / total) * 100.0

    if avg_conf >= 0.52 and low_pct <= 35.0:
        c5_status = "PASS"
        c5_detail = f"Độ tin cậy TB {avg_conf*100:.1f}% ({len(low_conf)} từ dưới 35%)."
    elif avg_conf >= 0.28:
        c5_status = "WARN"
        c5_detail = f"Độ tin cậy TB {avg_conf*100:.1f}% ({len(low_conf)} từ nên nghe kiểm tra lại)."
    else:
        c5_status = "FAIL"
        c5_detail = f"Độ tin cậy quá thấp ({avg_conf*100:.1f}%) — khả năng model lệch hoặc sai lời."
    checks.append({"id": "confidence", "label": "Độ tin cậy AI", "status": c5_status, "detail": c5_detail})
    flagged_ids.extend(low_conf)

    # 6) Tổng hợp kết quả & chấm điểm 0..100
    unique_flagged = sorted(set(flagged_ids))
    statuses = [c["status"] for c in checks]
    has_fail = "FAIL" in statuses
    warn_count = statuses.count("WARN")

    score = 100
    for st in statuses:
        if st == "FAIL":
            score -= 35
        elif st == "WARN":
            score -= 10
    score -= int(min(18, (len(unique_flagged) / total) * 25))
    score = max(0, min(100, score))

    if has_fail:
        overall = "FAIL"
        summary = "Kiểm định KHÔNG ĐẠT — phát hiện dấu hiệu lệch nhịp hoặc lỗi cấu trúc, nên kiểm tra lại trước khi xuất."
    elif warn_count > 0 or len(unique_flagged) > max(10, int(total * 0.25)):
        overall = "WARN"
        summary = f"Đạt cơ bản ({score}/100) — có {len(unique_flagged)} từ được đánh dấu nên nghe thử nhanh trước khi tải."
    else:
        overall = "PASS"
        summary = f"Kiểm định ĐẠT ({score}/100) — {total} từ khớp sóng giọng hát {vocal_match_pct:.1f}%, sẵn sàng tải xuống."

    checks.append({
        "id": "review_queue",
        "label": "Từ cần lưu ý",
        "status": "PASS" if len(unique_flagged) <= max(5, int(total * 0.15)) else "WARN",
        "detail": f"{len(unique_flagged)}/{total} từ được đánh dấu để nghe nhanh.",
    })

    return {
        "status": overall,
        "score": score,
        "can_download": overall != "FAIL",
        "summary": summary,
        "stats": {
            "total_words": total,
            "avg_confidence": avg_conf,
            "vocal_match_pct": vocal_match_pct,
            "flagged_count": len(unique_flagged),
        },
        "checks": checks,
        "flagged_word_ids": unique_flagged,
    }
