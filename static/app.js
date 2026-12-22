(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    audioFile: null,
    jobId: null,
    payload: null,
    peaks: [],
    flaggedSet: new Set(),
    activeWordIds: new Set(),
    lastRenderKey1: "",
    lastRenderKey2: "",
    editingWordId: null,
    pendingOffsetMs: 0,
    lyricMode: "auto",
    pollTimer: null,
  };

  const els = {
    hwBadge: $("hwBadge"),
    hwText: $("hwText"),
    audioDrop: $("audioDrop"),
    audioInput: $("audioInput"),
    audioName: $("audioName"),
    audioMeta: $("audioMeta"),
    lyricsArea: $("lyricsArea"),
    modePill: $("modePill"),
    lyricModeRow: $("lyricModeRow"),
    btnAddSongSplit: $("btnAddSongSplit"),
    btnLoadLyricFile: $("btnLoadLyricFile"),
    lyricFileInput: $("lyricFileInput"),
    formError: $("formError"),
    btnSync: $("btnSync"),
    btnSyncLabel: $("btnSyncLabel"),
    progressWrap: $("progressWrap"),
    progressMsg: $("progressMsg"),
    progressPct: $("progressPct"),
    progressBar: $("progressBar"),
    emptyState: $("emptyState"),
    resultStage: $("resultStage"),
    verifyBadge: $("verifyBadge"),
    songHeading: $("songHeading"),
    verifyScore: $("verifyScore"),
    verifySummary: $("verifySummary"),
    btnDownloadJson: $("btnDownloadJson"),
    btnDownloadLrc: $("btnDownloadLrc"),
    btnCopyJson: $("btnCopyJson"),
    checksGrid: $("checksGrid"),
    liveWord: $("liveWord"),
    liveLine: $("liveLine"),
    liveTrack1Tag: $("liveTrack1Tag"),
    liveTrack2: $("liveTrack2"),
    liveWord2: $("liveWord2"),
    liveLine2: $("liveLine2"),
    liveTrack2Tag: $("liveTrack2Tag"),
    waveCanvas: $("waveCanvas"),
    btnPlay: $("btnPlay"),
    playLabel: $("playLabel"),
    timecode: $("timecode"),
    speedSelect: $("speedSelect"),
    offsetSlider: $("offsetSlider"),
    offsetReadout: $("offsetReadout"),
    btnApplyOffset: $("btnApplyOffset"),
    audio: $("audioPlayer"),
    chkFlaggedOnly: $("chkFlaggedOnly"),
    flaggedToggleLabel: $("flaggedToggleLabel"),
    btnToggleBulkEdit: $("btnToggleBulkEdit"),
    bulkEditBtnLabel: $("bulkEditBtnLabel"),
    bulkEditPanel: $("bulkEditPanel"),
    bulkLyricsArea: $("bulkLyricsArea"),
    bulkEditStats: $("bulkEditStats"),
    bulkEditError: $("bulkEditError"),
    btnCancelBulkEdit: $("btnCancelBulkEdit"),
    btnApplyBulkEdit: $("btnApplyBulkEdit"),
    btnApplyBulkLabel: $("btnApplyBulkLabel"),
    wordsRibbon: $("wordsRibbon"),
    editDialog: $("editDialog"),
    editForm: $("editForm"),
    editWordText: $("editWordText"),
    editWordStart: $("editWordStart"),
    editWordEnd: $("editWordEnd"),
    btnCloseDialog: $("btnCloseDialog"),
    btnCancelEdit: $("btnCancelEdit"),
  };

  const STATUS_TEXT = { PASS: "ĐẠT", WARN: "CẦN KIỂM TRA", FAIL: "KHÔNG ĐẠT" };

  function fmtTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const m = Math.floor(s / 60);
    const r = (s - m * 60).toFixed(2).padStart(5, "0");
    return `${String(m).padStart(2, "0")}:${r}`;
  }

  function showError(msg) {
    if (!msg) {
      els.formError.hidden = true;
      els.formError.textContent = "";
      return;
    }
    els.formError.textContent = msg;
    els.formError.hidden = false;
  }

  function setLyricMode(mode) {
    state.lyricMode = mode === "smart_mix" ? "smart_mix" : "auto";
    document.querySelectorAll(".seg-btn[data-lmode]").forEach((btn) => {
      const active = btn.dataset.lmode === state.lyricMode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    updateModeIndicator();
  }

  function countSongsInTextarea(txt) {
    if (!txt) return 0;
    const dividerRe = /^\s*(?:[-=_*]{3,}(?:\s*[^\-=_*\r\n]{1,80}?\s*[-=_*]{3,})?|\[(?:bài|bai|song|track|part)\s*\d*[^\]]*\]|(?:bài|bai|song|track)\s*\d+\s*[:.\-].*)$/i;
    let count = 0;
    let hasContent = false;
    for (const ln of txt.split(/\r?\n/)) {
      if (dividerRe.test(ln)) {
        if (hasContent) { count += 1; hasContent = false; }
      } else if (ln.trim()) {
        hasContent = true;
      }
    }
    if (hasContent) count += 1;
    return count;
  }

  function updateModeIndicator() {
    const txt = els.lyricsArea.value.trim();
    const hasText = txt.length > 0;
    els.lyricModeRow.hidden = !hasText;
    const songCount = countSongsInTextarea(txt);
    if (!hasText) {
      els.modePill.textContent = "Chỉ có nhạc · Tự nghe";
    } else if (state.lyricMode === "smart_mix" || songCount >= 2) {
      els.modePill.textContent = songCount >= 2 ? `Mashup ${songCount} bài · Tự lọc` : "Remix / Mashup · Tự lọc";
    } else {
      els.modePill.textContent = "Có lời · Tự động 20ms";
    }
    els.modePill.classList.toggle("has-lyrics", hasText);
  }

  function setAudioFile(file) {
    if (!file) return;
    state.audioFile = file;
    els.audioName.textContent = file.name;
    els.audioMeta.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
    els.audioDrop.classList.add("loaded");
    els.btnSync.disabled = false;
    showError("");
  }

  async function loadHardware() {
    try {
      const res = await fetch("/api/hardware");
      if (!res.ok) return;
      const hw = await res.json();
      els.hwText.textContent = hw.device_label;
      els.hwBadge.title = hw.note || hw.device_label;
      els.hwBadge.classList.toggle("gpu", Boolean(hw.cuda_available));
    } catch (_) {
      els.hwText.textContent = "Sẵn sàng";
    }
  }

  function setProgress(pct, msg) {
    const clamped = Math.max(0, Math.min(100, Math.round(pct * 100)));
    els.progressWrap.hidden = false;
    els.progressMsg.textContent = msg || "Đang xử lý...";
    els.progressPct.textContent = `${clamped}%`;
    els.progressBar.style.width = `${clamped}%`;
    const track = els.progressBar.parentElement;
    if (track) track.setAttribute("aria-valuenow", String(clamped));
  }

  async function startSync() {
    if (!state.audioFile) {
      showError("Vui lòng chọn file nhạc trước.");
      return;
    }
    showError("");
    els.btnSync.disabled = true;
    els.btnSyncLabel.textContent = "Đang xử lý...";
    setProgress(0.04, "Đang gửi file lên bộ xử lý...");

    const fd = new FormData();
    fd.append("audio", state.audioFile);
    fd.append("lyrics_text", els.lyricsArea.value || "");
    fd.append("lyric_mode", state.lyricMode || "auto");

    try {
      const res = await fetch("/api/sync", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Không thể khởi chạy đồng bộ.");
      state.jobId = data.job_id;
      try { history.replaceState(null, "", `?job=${encodeURIComponent(state.jobId)}`); } catch (_) {}
      pollStatus();
    } catch (err) {
      showError(err.message);
      els.btnSync.disabled = false;
      els.btnSyncLabel.textContent = "Tạo lời từng từ";
      els.progressWrap.hidden = true;
    }
  }

  function pollStatus() {
    clearTimeout(state.pollTimer);
    if (!state.jobId) return;
    state.pollTimer = setTimeout(async () => {
      try {
        const res = await fetch(`/api/status/${state.jobId}`);
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Lỗi đọc trạng thái.");

        if (data.state === "processing") {
          setProgress(data.progress || 0.1, data.message);
          pollStatus();
          return;
        }
        if (data.state === "error") {
          throw new Error(data.message || "Quá trình xử lý gặp lỗi.");
        }
        if (data.state === "ready") {
          setProgress(1, data.message);
          state.payload = data.payload;
          state.peaks = data.peaks || [];
          state.pendingOffsetMs = 0;
          els.offsetSlider.value = "0";
          els.offsetReadout.textContent = "0 ms";
          els.btnApplyOffset.hidden = true;
          els.audio.src = data.audio_url;
          renderVerificationAndWords();
          els.emptyState.hidden = true;
          els.resultStage.hidden = false;
          els.btnSync.disabled = false;
          els.btnSyncLabel.textContent = "Tạo lại";
        }
      } catch (err) {
        showError(err.message);
        els.btnSync.disabled = false;
        els.btnSyncLabel.textContent = "Tạo lời từng từ";
      }
    }, 650);
  }

  function renderVerificationAndWords() {
    const p = state.payload;
    if (!p) return;
    const ver = p.verification;
    state.flaggedSet = new Set(ver.flagged_word_ids || []);

    els.songHeading.textContent = p.song;
    els.verifyBadge.textContent = STATUS_TEXT[ver.status] || ver.status;
    els.verifyBadge.className = `status-badge ${ver.status}`;
    els.verifyScore.textContent = `${ver.score}/100`;
    const meta = p.meta || {};
    let srcPrefix = "";
    if (meta.edited_manually) srcPrefix = "[Đã sửa trực tiếp · CTC 20ms] ";
    else if (meta.lyric_source === "user_smart_mix") {
      const st = meta.smart_mix_stats || {};
      const pct = Math.round((st.coverage || 0) * 100);
      srcPrefix = `[Lọc Remix/Mashup · khớp ${pct}% · ${st.matched_blocks || 1} đoạn] `;
    }
    else if (meta.lyric_source === "shazam+lrclib") srcPrefix = `[Lời gốc LRCLIB: ${meta.matched_track || "khớp"}] `;
    else if (meta.lyric_source === "mashup_lrclib_rag") {
      const pct = Math.round((meta.repair_coverage || 0) * 100);
      const trs = (meta.matched_tracks || []).join(" + ");
      srcPrefix = `[Phục hồi lời gốc ${pct}%: ${trs || "LRCLIB"}] `;
    }
    else if (meta.lyric_source === "ai_asr") srcPrefix = `[AI tự nghe · ${meta.whisper_model || "ASR"}] `;
    els.verifySummary.textContent = srcPrefix + ver.summary;
    if (!els.bulkEditPanel.hidden) toggleBulkEditor(false);

    els.btnDownloadJson.disabled = !ver.can_download;
    els.btnDownloadLrc.disabled = !ver.can_download;
    els.flaggedToggleLabel.textContent = `Chỉ xem từ cần lưu ý (${state.flaggedSet.size})`;

    els.checksGrid.innerHTML = "";
    for (const chk of ver.checks || []) {
      const box = document.createElement("div");
      box.className = "check-item";
      const head = document.createElement("div");
      head.className = "check-head";
      const lbl = document.createElement("span");
      lbl.textContent = chk.label;
      const st = document.createElement("span");
      st.className = `check-state ${chk.status}`;
      st.textContent = STATUS_TEXT[chk.status] || chk.status;
      head.append(lbl, st);
      const det = document.createElement("div");
      det.className = "check-detail";
      det.textContent = chk.detail;
      box.append(head, det);
      els.checksGrid.appendChild(box);
    }

    renderWordsRibbon();
    drawWaveform(0);
    state.lastRenderKey1 = "";
    state.lastRenderKey2 = "";
    state.activeWordIds = new Set();
    els.timecode.textContent = `00:00.00 / ${fmtTime(p.duration)}`;
    const firstT1 = (p.lines || []).find((l) => Number(l.track || 1) === 1);
    const firstT2 = firstT1
      ? (p.lines || []).find(
          (l) => Number(l.track || 1) > 1 && Math.min(firstT1.end, l.end) - Math.max(firstT1.start, l.start) >= 0.15
        )
      : null;
    if (firstT1) {
      els.liveWord.textContent = firstT1.words[0]?.text || "—";
      renderActiveLine(els.liveLine, firstT1, null);
    }
    if (firstT2) {
      els.liveTrack2.hidden = false;
      els.liveTrack1Tag.hidden = false;
      els.liveTrack1Tag.textContent = firstT1?.source ? `LỚP 1 · ${firstT1.source}` : "LỚP 1";
      els.liveTrack2Tag.textContent = firstT2.source ? `CHỒNG LỜI · ${firstT2.source}` : "CHỒNG LỜI · LỚP 2";
      els.liveWord2.textContent = firstT2.words[0]?.text || "—";
      els.liveLine2.textContent = firstT2.text;
    } else {
      els.liveTrack2.hidden = true;
      els.liveTrack1Tag.hidden = true;
    }
  }

  function renderWordsRibbon() {
    const p = state.payload;
    if (!p) return;
    const onlyFlagged = els.chkFlaggedOnly.checked;
    els.wordsRibbon.innerHTML = "";

    for (const ln of p.lines || []) {
      const visibleWords = onlyFlagged
        ? ln.words.filter((w) => state.flaggedSet.has(w.id))
        : ln.words;
      if (!visibleWords.length) continue;

      const row = document.createElement("div");
      const trackNo = Number(ln.track || 1);
      row.className = "line-row" + (trackNo > 1 ? " track-2-row" : "") + (ln.overlap ? " overlap-row" : "");
      row.dataset.line = String(ln.line);
      row.dataset.track = String(trackNo);

      const num = document.createElement("span");
      num.className = "line-num mono";
      num.textContent = trackNo > 1 ? "L2" : String(ln.line);

      const wrap = document.createElement("div");
      wrap.className = "line-words";

      for (const w of visibleWords) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className =
          "w-chip" +
          (trackNo > 1 ? " track-2" : "") +
          (state.flaggedSet.has(w.id) ? " flagged" : "");
        btn.dataset.wid = String(w.id);
        btn.textContent = w.text;
        const srcHint = ln.source ? ` | ${ln.source}` : "";
        btn.title = `${fmtTime(w.start)} → ${fmtTime(w.end)} | Tin cậy ${Math.round((w.confidence || 0) * 100)}%${srcHint}`;
        btn.addEventListener("click", () => {
          const t = Math.max(0, w.start + state.pendingOffsetMs / 1000 - 0.03);
          els.audio.currentTime = t;
          els.audio.play().catch(() => {});
        });
        btn.addEventListener("dblclick", (e) => {
          e.preventDefault();
          openEditWord(w);
        });
        wrap.appendChild(btn);
      }

      if (trackNo > 1) {
        const badge = document.createElement("span");
        badge.className = "line-meta-tag";
        badge.textContent = ln.source ? `CHỒNG · ${ln.source}` : "CHỒNG LỜI";
        row.append(num, badge, wrap);
      } else {
        row.append(num, wrap);
      }
      els.wordsRibbon.appendChild(row);
    }

    if (!els.wordsRibbon.children.length) {
      const msg = document.createElement("div");
      msg.className = "ribbon-hint";
      msg.textContent = "Không có từ nào bị gắn cờ cần lưu ý.";
      els.wordsRibbon.appendChild(msg);
    }
  }

  function updateBulkStats() {
    const raw = els.bulkLyricsArea.value || "";
    const lines = raw.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    const words = lines.reduce((acc, ln) => acc + ln.split(/\s+/).filter(Boolean).length, 0);
    els.bulkEditStats.textContent = `${lines.length} dòng · ${words} từ`;
  }

  function showBulkError(msg) {
    if (!msg) {
      els.bulkEditError.hidden = true;
      els.bulkEditError.textContent = "";
      return;
    }
    els.bulkEditError.textContent = msg;
    els.bulkEditError.hidden = false;
  }

  function serializeLinesForBulkEdit(lines) {
    // Gộp cặp câu chồng thời gian (track 1 + track 2) thành cú pháp `Câu 1 || Câu 2` để người dùng sửa trực quan
    const usedT2 = new Set();
    const out = [];
    const t2Lines = (lines || []).filter((l) => Number(l.track || 1) > 1);
    for (const ln of lines || []) {
      if (Number(ln.track || 1) > 1) continue;
      const ovT2 = t2Lines.find(
        (b) => !usedT2.has(b.line) && Math.min(ln.end, b.end) - Math.max(ln.start, b.start) >= 0.15
      );
      if (ovT2) {
        usedT2.add(ovT2.line);
        out.push(`${ln.text} || ${ovT2.text}`);
      } else {
        out.push(ln.text);
      }
    }
    for (const b of t2Lines) {
      if (!usedT2.has(b.line)) out.push(b.text);
    }
    return out.join("\n");
  }

  function toggleBulkEditor(forceOpen) {
    if (!state.payload) return;
    const willOpen = typeof forceOpen === "boolean" ? forceOpen : els.bulkEditPanel.hidden;
    if (willOpen) {
      els.bulkLyricsArea.value = serializeLinesForBulkEdit(state.payload.lines);
      updateBulkStats();
      showBulkError("");
      els.bulkEditPanel.hidden = false;
      els.bulkEditBtnLabel.textContent = "Đóng khung sửa";
      els.bulkLyricsArea.focus();
    } else {
      els.bulkEditPanel.hidden = true;
      els.bulkEditBtnLabel.textContent = "Sửa lời trực tiếp";
      showBulkError("");
    }
  }

  async function applyBulkRealign() {
    if (!state.jobId) return;
    const edited = (els.bulkLyricsArea.value || "").trim();
    if (!edited) {
      showBulkError("Lời bài hát không được để trống.");
      return;
    }
    showBulkError("");
    els.btnApplyBulkEdit.disabled = true;
    els.btnApplyBulkLabel.textContent = "Đang căn lại CTC 20ms...";
    try {
      const res = await fetch(`/api/realign/${state.jobId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lyrics_text: edited }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Không thể căn lại lời.");
      state.payload = data.payload;
      state.pendingOffsetMs = 0;
      els.offsetSlider.value = "0";
      els.offsetReadout.textContent = "0 ms";
      els.btnApplyOffset.hidden = true;
      toggleBulkEditor(false);
      renderVerificationAndWords();
    } catch (err) {
      showBulkError(err.message);
    } finally {
      els.btnApplyBulkEdit.disabled = false;
      els.btnApplyBulkLabel.textContent = "Lưu lời & Căn lại 20ms";
    }
  }

  function openEditWord(w) {
    state.editingWordId = w.id;
    els.editWordText.value = w.text;
    els.editWordStart.value = w.start.toFixed(2);
    els.editWordEnd.value = w.end.toFixed(2);
    els.editDialog.showModal();
  }

  async function persistAndReverify(offsetMs) {
    if (!state.jobId || !state.payload) return;
    try {
      const res = await fetch(`/api/reverify/${state.jobId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          words: state.payload.words,
          offset_ms: offsetMs,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi kiểm định lại.");
      state.payload = data.payload;
      state.pendingOffsetMs = 0;
      els.offsetSlider.value = "0";
      els.offsetReadout.textContent = "0 ms";
      els.btnApplyOffset.hidden = true;
      renderVerificationAndWords();
    } catch (err) {
      showError(err.message);
    }
  }

  function drawWaveform(currentTime) {
    const canvas = els.waveCanvas;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const peaks = state.peaks;
    const dur = state.payload ? state.payload.duration : 1;
    const prog = dur > 0 ? Math.max(0, Math.min(1, currentTime / dur)) : 0;
    const barW = peaks.length ? W / peaks.length : 4;

    for (let i = 0; i < peaks.length; i++) {
      const x = i * barW;
      const bh = Math.max(3, peaks[i] * (H - 12));
      const y = (H - bh) * 0.5;
      ctx.fillStyle = i / peaks.length <= prog ? "#d97b38" : "#384152";
      ctx.fillRect(x, y, Math.max(1.2, barW - 1), bh);
    }

    const px = prog * W;
    ctx.fillStyle = "#f2f4f8";
    ctx.fillRect(px - 1, 0, 2, H);
  }

  function renderActiveLine(container, lnObj, activeWid) {
    container.innerHTML = "";
    if (!lnObj) return;
    for (const lw of lnObj.words) {
      const sp = document.createElement("span");
      sp.textContent = lw.text;
      if (lw.id === activeWid) sp.className = "on";
      container.appendChild(sp);
    }
  }

  function resolveTrackPlayback(trackNo, adj) {
    const isPrimary = trackNo === 1;
    const lines = (state.payload?.lines || []).filter((l) =>
      isPrimary ? Number(l.track || 1) === 1 : Number(l.track || 1) > 1
    );
    if (!lines.length) return { line: null, word: null, isActive: false };

    // 1) Ưu tiên khớp chính xác từ đang hát trong [start, end]
    for (const ln of lines) {
      if (adj < ln.start - 0.02 || adj > ln.end + 0.02) continue;
      for (const w of ln.words) {
        if (adj >= w.start && adj <= w.end) {
          return { line: ln, word: w, isActive: true };
        }
      }
    }

    // 2) Nếu nằm trong khoảng hở giữa 2 từ cùng 1 câu -> GIỮ TỪ GẦN NHẤT VỪA HÁT (không bao giờ nhảy ngược về từ đầu câu!)
    for (const ln of lines) {
      if (adj >= ln.start && adj <= ln.end) {
        let held = ln.words[0] || null;
        for (const w of ln.words) {
          if (w.start <= adj) held = w;
          else break;
        }
        return { line: ln, word: held, isActive: true };
      }
    }

    // Lớp chồng lời 2 chỉ hiện khi thực sự nằm trong khung giờ đang hát chồng
    if (!isPrimary) return { line: null, word: null, isActive: false };

    // 3) Khoảng nghỉ giữa 2 câu trên lớp chính:
    //    - Nếu mới hát xong <= 2.0s -> giữ câu vừa hát (chữ cuối) để tránh giật
    //    - Nếu nghỉ nhạc dạo dài hơn -> hiện trước câu sắp vào (không tô đậm chữ) với biểu tượng ♪
    let prevLn = null;
    let nextLn = null;
    for (const ln of lines) {
      if (ln.end < adj) prevLn = ln;
      else if (!nextLn && ln.start > adj) {
        nextLn = ln;
        break;
      }
    }
    if (prevLn && adj - prevLn.end <= 2.0) {
      const lastW = prevLn.words[prevLn.words.length - 1] || null;
      return { line: prevLn, word: lastW, isActive: false };
    }
    if (nextLn) {
      return { line: nextLn, word: null, isActive: false, isInstrumental: true };
    }
    if (prevLn) {
      return { line: prevLn, word: null, isActive: false, isInstrumental: true };
    }
    return { line: null, word: null, isActive: false };
  }

  function syncPlayhead() {
    if (!state.payload) return;
    const now = els.audio.currentTime || 0;
    const adj = now - state.pendingOffsetMs / 1000;
    els.timecode.textContent = `${fmtTime(now)} / ${fmtTime(state.payload.duration)}`;
    drawWaveform(now);

    const t1 = resolveTrackPlayback(1, adj);
    const t2 = resolveTrackPlayback(2, adj);
    const found1 = t1.isActive ? t1.word : null;
    const found2 = t2.isActive ? t2.word : null;
    const line1 = t1.line;
    const line2 = t2.line;

    const newIds = new Set();
    if (found1) newIds.add(found1.id);
    if (found2) newIds.add(found2.id);

    const changed =
      newIds.size !== state.activeWordIds.size ||
      [...newIds].some((id) => !state.activeWordIds.has(id));

    if (changed) {
      for (const oldId of state.activeWordIds) {
        if (!newIds.has(oldId)) {
          const oldEl = els.wordsRibbon.querySelector(`.w-chip[data-wid="${oldId}"]`);
          if (oldEl) oldEl.classList.remove("active");
        }
      }
      for (const id of newIds) {
        if (!state.activeWordIds.has(id)) {
          const el = els.wordsRibbon.querySelector(`.w-chip[data-wid="${id}"]`);
          if (el) {
            el.classList.add("active");
            if (found1 && id === found1.id) el.scrollIntoView({ block: "nearest", behavior: "smooth" });
          }
        }
      }
      state.activeWordIds = newIds;
    }

    const displayWord1 = t1.isInstrumental ? "♪" : (t1.word ? t1.word.text : "—");
    const renderKey1 = `${line1 ? line1.line : "none"}:${t1.word ? t1.word.id : "none"}:${displayWord1}`;
    if (renderKey1 !== state.lastRenderKey1) {
      state.lastRenderKey1 = renderKey1;
      els.liveWord.textContent = displayWord1;
      if (line1) renderActiveLine(els.liveLine, line1, t1.word ? t1.word.id : null);
      else els.liveLine.innerHTML = "";
    }
    if (found1 && (found1.end - found1.start) >= 0.25) {
      const pct1 = Math.max(0, Math.min(100, ((adj - found1.start) / Math.max(0.05, found1.end - found1.start)) * 100));
      els.liveWord.style.setProperty("--sustain-pct", `${pct1.toFixed(1)}%`);
    } else {
      els.liveWord.style.setProperty("--sustain-pct", "0%");
    }

    // Hiển thị lớp 2 (CHỒNG LỜI) đồng thời ngay khi 2 bài hát đang chồng nhau!
    const hasT2 = Boolean(line2 || found2);
    const displayWord2 = t2.word ? t2.word.text : "—";
    const renderKey2 = hasT2
      ? `on:${line2 ? line2.line : "none"}:${t2.word ? t2.word.id : "none"}:${line1?.source || ""}:${line2?.source || ""}`
      : "off";
    if (renderKey2 !== state.lastRenderKey2) {
      state.lastRenderKey2 = renderKey2;
      if (hasT2) {
        els.liveTrack2.hidden = false;
        els.liveTrack1Tag.hidden = false;
        els.liveTrack1Tag.textContent = line1?.source ? `LỚP 1 · ${line1.source}` : "LỚP 1";
        els.liveTrack2Tag.textContent = line2?.source ? `CHỒNG LỜI · ${line2.source}` : "CHỒNG LỜI · LỚP 2";
        els.liveWord2.textContent = displayWord2;
        renderActiveLine(els.liveLine2, line2, t2.word ? t2.word.id : null);
      } else {
        els.liveTrack2.hidden = true;
        els.liveTrack1Tag.hidden = true;
      }
    }
    if (hasT2 && found2 && (found2.end - found2.start) >= 0.25) {
      const pct2 = Math.max(0, Math.min(100, ((adj - found2.start) / Math.max(0.05, found2.end - found2.start)) * 100));
      els.liveWord2.style.setProperty("--sustain-pct", `${pct2.toFixed(1)}%`);
    } else {
      els.liveWord2.style.setProperty("--sustain-pct", "0%");
    }

    if (!els.audio.paused) requestAnimationFrame(syncPlayhead);
  }

  // Event bindings
  els.audioDrop.addEventListener("click", () => els.audioInput.click());
  els.audioDrop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.audioInput.click();
    }
  });
  els.audioDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.audioDrop.classList.add("dragover");
  });
  els.audioDrop.addEventListener("dragleave", () => els.audioDrop.classList.remove("dragover"));
  els.audioDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    els.audioDrop.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) setAudioFile(e.dataTransfer.files[0]);
  });
  els.audioInput.addEventListener("change", () => {
    if (els.audioInput.files && els.audioInput.files[0]) setAudioFile(els.audioInput.files[0]);
    els.audioInput.value = "";
  });

  els.lyricsArea.addEventListener("input", updateModeIndicator);
  document.querySelectorAll(".seg-btn[data-lmode]").forEach((btn) => {
    btn.addEventListener("click", () => setLyricMode(btn.dataset.lmode));
  });
  els.btnAddSongSplit.addEventListener("click", () => {
    const cur = els.lyricsArea.value.trimEnd();
    let maxIdx = 0;
    for (const m of cur.matchAll(/---\s*Bài\s*(\d+)/gi)) {
      maxIdx = Math.max(maxIdx, parseInt(m[1], 10) || 0);
    }
    const nextIdx = cur ? Math.max(maxIdx + 1, countSongsInTextarea(cur) + 1, 2) : 1;
    els.lyricsArea.value = (cur ? cur + `\n\n--- Bài ${nextIdx} ---\n` : "--- Bài 1 ---\n");
    setLyricMode("smart_mix");
    els.lyricsArea.focus();
    els.lyricsArea.scrollTop = els.lyricsArea.scrollHeight;
  });
  els.btnLoadLyricFile.addEventListener("click", () => els.lyricFileInput.click());
  els.lyricFileInput.addEventListener("change", async () => {
    const files = Array.from(els.lyricFileInput.files || []);
    if (files.length === 1) {
      const cur = els.lyricsArea.value.trimEnd();
      const content = (await files[0].text()).trim();
      const stem = files[0].name.replace(/\.[^.]+$/, "");
      // Nếu đang ở chế độ Remix/Mashup và ô lời đã kết thúc bằng dấu ngăn '--- Bài N ---' -> chèn nối tiếp!
      if (cur && /---\s*Bài\s*\d+[^-\r\n]*---\s*$/i.test(cur)) {
        els.lyricsArea.value = `${cur}\n${content}`;
      } else if (cur && state.lyricMode === "smart_mix") {
        const nextIdx = Math.max(countSongsInTextarea(cur) + 1, 2);
        els.lyricsArea.value = `${cur}\n\n--- Bài ${nextIdx}: ${stem} ---\n${content}`;
      } else {
        els.lyricsArea.value = content;
      }
      updateModeIndicator();
    } else if (files.length > 1) {
      const cur = els.lyricsArea.value.trimEnd();
      const startIdx = (cur && state.lyricMode === "smart_mix") ? countSongsInTextarea(cur) + 1 : 1;
      const parts = (cur && state.lyricMode === "smart_mix") ? [cur] : [];
      for (let i = 0; i < files.length; i++) {
        const stem = files[i].name.replace(/\.[^.]+$/, "");
        const content = (await files[i].text()).trim();
        parts.push(`--- Bài ${startIdx + i}: ${stem} ---\n${content}`);
      }
      els.lyricsArea.value = parts.join("\n\n");
      setLyricMode("smart_mix");
    }
    els.lyricFileInput.value = "";
  });

  els.btnSync.addEventListener("click", startSync);

  els.btnPlay.addEventListener("click", () => {
    if (els.audio.paused) els.audio.play().catch(() => {});
    else els.audio.pause();
  });
  els.audio.addEventListener("play", () => {
    els.playLabel.textContent = "Tạm dừng";
    requestAnimationFrame(syncPlayhead);
  });
  els.audio.addEventListener("pause", () => { els.playLabel.textContent = "Phát"; });
  els.audio.addEventListener("timeupdate", syncPlayhead);
  els.speedSelect.addEventListener("change", () => {
    els.audio.playbackRate = parseFloat(els.speedSelect.value) || 1;
  });

  els.waveCanvas.addEventListener("click", (e) => {
    if (!state.payload) return;
    const rect = els.waveCanvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    els.audio.currentTime = frac * state.payload.duration;
    syncPlayhead();
  });

  els.offsetSlider.addEventListener("input", () => {
    state.pendingOffsetMs = parseInt(els.offsetSlider.value, 10) || 0;
    els.offsetReadout.textContent = `${state.pendingOffsetMs > 0 ? "+" : ""}${state.pendingOffsetMs} ms`;
    els.btnApplyOffset.hidden = state.pendingOffsetMs === 0;
  });
  els.btnApplyOffset.addEventListener("click", () => persistAndReverify(state.pendingOffsetMs));
  els.chkFlaggedOnly.addEventListener("change", renderWordsRibbon);
  els.btnToggleBulkEdit.addEventListener("click", () => toggleBulkEditor());
  els.btnCancelBulkEdit.addEventListener("click", () => toggleBulkEditor(false));
  els.bulkLyricsArea.addEventListener("input", updateBulkStats);
  els.btnApplyBulkEdit.addEventListener("click", applyBulkRealign);

  els.btnDownloadJson.addEventListener("click", () => {
    if (state.jobId) window.location.href = `/api/download/${state.jobId}?fmt=json`;
  });
  els.btnDownloadLrc.addEventListener("click", () => {
    if (state.jobId) window.location.href = `/api/download/${state.jobId}?fmt=lrc`;
  });
  els.btnCopyJson.addEventListener("click", async () => {
    if (!state.payload) return;
    const txt = JSON.stringify(state.payload, null, 2);
    try {
      await navigator.clipboard.writeText(txt);
      els.btnCopyJson.textContent = "Đã sao chép";
      setTimeout(() => { els.btnCopyJson.textContent = "Sao chép JSON"; }, 1600);
    } catch (_) {
      showError("Trình duyệt chặn clipboard — hãy dùng nút Tải word_sync.json.");
    }
  });

  els.btnCloseDialog.addEventListener("click", () => els.editDialog.close());
  els.btnCancelEdit.addEventListener("click", () => els.editDialog.close());
  els.editForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.payload || state.editingWordId === null) return;
    const w = state.payload.words.find((x) => x.id === state.editingWordId);
    if (w) {
      w.text = els.editWordText.value.trim() || w.text;
      w.start = Math.max(0, parseFloat(els.editWordStart.value) || w.start);
      w.end = Math.max(w.start + 0.04, parseFloat(els.editWordEnd.value) || w.end);
    }
    els.editDialog.close();
    await persistAndReverify(state.pendingOffsetMs);
  });

  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && !["TEXTAREA", "INPUT", "SELECT"].includes(document.activeElement?.tagName)) {
      if (!els.resultStage.hidden) {
        e.preventDefault();
        els.btnPlay.click();
      }
    }
  });

  loadHardware();
  updateModeIndicator();
  const initialJob = new URLSearchParams(window.location.search).get("job");
  if (initialJob) {
    state.jobId = initialJob;
    pollStatus();
  }
})();
