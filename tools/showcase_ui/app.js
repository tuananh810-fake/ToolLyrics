(() => {
  const state = {
    video: null,
    style: "apple3d",
    theme: "arctic",
    c1: "#38bdf8",
    c2: "#ec4899",
    fps: 60,
    height: 1080,
    timeSec: 2.0,
    rendering: false,
    lastJobId: null,
    defaults: {},
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    videoInput: $("videoInput"),
    dropzone: $("dropzone"),
    previewWrap: $("previewWrap"),
    previewImg: $("previewImg"),
    previewVideo: $("previewVideo"),
    previewVideoBadge: $("previewVideoBadge"),
    previewPlayFab: $("previewPlayFab"),
    previewVideoBtn: $("previewVideoBtn"),
    previewBusy: $("previewBusy"),
    resultWrap: $("resultWrap"),
    resultVideo: $("resultVideo"),
    scrubberBar: $("scrubberBar"),
    timeSlider: $("timeSlider"),
    timeReadout: $("timeReadout"),
    resultActions: $("resultActions"),
    resultFileLabel: $("resultFileLabel"),
    downloadBtn: $("downloadBtn"),
    openFolderBtn: $("openFolderBtn"),
    backToEditBtn: $("backToEditBtn"),
    videoMetaBadge: $("videoMetaBadge"),
    metaFileName: $("metaFileName"),
    metaSpecs: $("metaSpecs"),
    hwBadge: $("hwBadge"),
    changeVideoBtn: $("changeVideoBtn"),
    styleGrid: $("styleGrid"),
    themeGrid: $("themeGrid"),
    customColorBox: $("customColorBox"),
    colorPrimary: $("colorPrimary"),
    colorSecondary: $("colorSecondary"),
    exportBtn: $("exportBtn"),
    progressPanel: $("progressPanel"),
    progressText: $("progressText"),
    progressPct: $("progressPct"),
    progressFill: $("progressFill"),
    errorBanner: $("errorBanner"),
  };

  let previewTimer = null;
  let previewAbort = null;
  let previewClipAbort = null;
  let currentBlobUrl = null;
  let currentClipUrl = null;
  let clipLoading = false;

  function fmtTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = (s % 60).toFixed(1).padStart(4, "0");
    return `${mm}:${ss}`;
  }

  function showError(msg) {
    if (!msg) {
      el.errorBanner.hidden = true;
      el.errorBanner.textContent = "";
      return;
    }
    el.errorBanner.textContent = msg;
    el.errorBanner.hidden = false;
  }

  function stopPreviewVideo() {
    if (previewClipAbort) {
      previewClipAbort.abort();
      previewClipAbort = null;
    }
    el.previewVideo.pause();
    el.previewVideo.hidden = true;
    el.previewVideoBadge.hidden = true;
    el.previewImg.hidden = false;
    el.previewPlayFab.hidden = false;
    el.previewPlayFab.disabled = false;
    el.previewVideoBtn.disabled = false;
    el.previewVideoBtn.textContent = "▶ Xem trước video (4s)";
    clipLoading = false;
  }

  function showStageMode(mode) {
    if (mode !== "preview") stopPreviewVideo();
    el.dropzone.hidden = mode !== "empty";
    el.previewWrap.hidden = mode !== "preview";
    el.resultWrap.hidden = mode !== "result";
    el.scrubberBar.hidden = mode !== "preview";
    el.resultActions.hidden = mode !== "result";
  }

  function renderStyleCards(styles) {
    el.styleGrid.innerHTML = "";
    styles.forEach((st) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "style-card";
      btn.dataset.style = st.id;
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", String(state.style === st.id));
      btn.innerHTML = `<span class="style-title">${st.name}</span><span class="style-desc">${st.desc}</span>`;
      btn.addEventListener("click", () => {
        if (state.rendering) return;
        state.style = st.id;
        syncSelectors();
        if (state.video) {
          showStageMode("preview");
          schedulePreview(0);
        }
      });
      el.styleGrid.appendChild(btn);
    });
  }

  function renderThemeChips(themes) {
    el.themeGrid.innerHTML = "";
    themes.forEach((th) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "theme-chip";
      btn.dataset.theme = th.id;
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", String(state.theme === th.id));
      const grad = th.prism
        ? "conic-gradient(#22d3ee, #a855f7, #ec4899, #facc15, #10b981, #22d3ee)"
        : `linear-gradient(135deg, ${th.c1}, ${th.c2})`;
      btn.innerHTML = `<span class="swatch-dot" style="background:${grad}"></span><span>${th.name}</span>`;
      btn.addEventListener("click", () => selectTheme(th.id));
      el.themeGrid.appendChild(btn);
    });

    const customBtn = document.createElement("button");
    customBtn.type = "button";
    customBtn.className = "theme-chip full-span";
    customBtn.dataset.theme = "custom";
    customBtn.setAttribute("role", "radio");
    customBtn.setAttribute("aria-checked", String(state.theme === "custom"));
    customBtn.innerHTML = `<span class="swatch-dot" id="customSwatchDot" style="background:linear-gradient(135deg,${state.c1},${state.c2})"></span><span>Tự phối 2 màu riêng...</span>`;
    customBtn.addEventListener("click", () => selectTheme("custom"));
    el.themeGrid.appendChild(customBtn);
  }

  function selectTheme(themeId) {
    if (state.rendering) return;
    state.theme = themeId;
    syncSelectors();
    if (state.video) {
      showStageMode("preview");
      schedulePreview(0);
    }
  }

  function syncSelectors() {
    el.styleGrid.querySelectorAll(".style-card").forEach((b) => {
      b.setAttribute("aria-checked", String(b.dataset.style === state.style));
    });
    el.themeGrid.querySelectorAll(".theme-chip").forEach((b) => {
      b.setAttribute("aria-checked", String(b.dataset.theme === state.theme));
    });
    el.customColorBox.hidden = state.theme !== "custom";
    const dot = document.getElementById("customSwatchDot");
    if (dot) dot.style.background = `linear-gradient(135deg, ${state.c1}, ${state.c2})`;
  }

  function applyLoadedVideo(v) {
    state.video = v;
    state.timeSec = Math.min(Math.max(1.2, v.duration * 0.4), Math.max(0.1, v.duration - 0.1));
    el.metaFileName.textContent = v.filename;
    el.metaSpecs.textContent = `${v.width}×${v.height} · ${v.duration}s`;
    el.videoMetaBadge.hidden = false;

    el.timeSlider.min = "0";
    el.timeSlider.max = String(Math.max(0.1, v.duration - 0.05).toFixed(2));
    el.timeSlider.value = state.timeSec.toFixed(1);
    el.timeReadout.textContent = `${fmtTime(state.timeSec)} / ${fmtTime(v.duration)}`;
    el.exportBtn.disabled = false;
    showError("");
    showStageMode("preview");
    schedulePreview(0);
  }

  function schedulePreview(delayMs = 120) {
    if (!state.video) return;
    stopPreviewVideo();
    clearTimeout(previewTimer);
    previewTimer = setTimeout(fetchPreview, delayMs);
  }

  async function playPreviewClip() {
    if (!state.video || state.rendering || clipLoading) return;
    if (previewClipAbort) previewClipAbort.abort();
    previewClipAbort = new AbortController();
    clipLoading = true;
    showError("");
    el.previewPlayFab.disabled = true;
    el.previewVideoBtn.disabled = true;
    el.previewVideoBtn.textContent = "Đang tạo clip...";
    el.previewBusy.textContent = "Đang dựng đoạn video xem trước (~2 giây)...";
    el.previewBusy.hidden = false;

    const qs = new URLSearchParams({
      style: state.style,
      theme: state.theme,
      t: state.timeSec.toFixed(2),
      dur: "4.0",
      c1: state.c1,
      c2: state.c2,
    });
    try {
      const res = await fetch(`/api/preview-video/${state.video.video_id}?${qs}`, { signal: previewClipAbort.signal });
      if (!res.ok) throw new Error(await res.text());
      const blob = await res.blob();
      const nextUrl = URL.createObjectURL(blob);
      el.previewVideo.src = nextUrl;
      if (currentClipUrl) URL.revokeObjectURL(currentClipUrl);
      currentClipUrl = nextUrl;

      el.previewImg.hidden = true;
      el.previewPlayFab.hidden = true;
      el.previewVideo.hidden = false;
      el.previewVideoBadge.hidden = false;
      el.previewVideoBtn.textContent = "↻ Dựng lại từ giây này";
      await el.previewVideo.play().catch(() => {});
    } catch (err) {
      if (err.name !== "AbortError") showError("Không tạo được đoạn video xem trước.");
    } finally {
      clipLoading = false;
      el.previewBusy.hidden = true;
      el.previewBusy.textContent = "Đang cập nhật xem trước...";
      el.previewPlayFab.disabled = false;
      el.previewVideoBtn.disabled = false;
    }
  }

  async function fetchPreview() {
    if (!state.video) return;
    if (previewAbort) previewAbort.abort();
    previewAbort = new AbortController();
    el.previewBusy.hidden = false;
    const qs = new URLSearchParams({
      style: state.style,
      theme: state.theme,
      t: state.timeSec.toFixed(2),
      c1: state.c1,
      c2: state.c2,
    });
    try {
      const res = await fetch(`/api/preview/${state.video.video_id}?${qs}`, { signal: previewAbort.signal });
      if (!res.ok) throw new Error(await res.text());
      const blob = await res.blob();
      const nextUrl = URL.createObjectURL(blob);
      el.previewImg.src = nextUrl;
      if (currentBlobUrl) URL.revokeObjectURL(currentBlobUrl);
      currentBlobUrl = nextUrl;
    } catch (err) {
      if (err.name !== "AbortError") showError("Không tải được ảnh xem trước.");
    } finally {
      el.previewBusy.hidden = true;
    }
  }

  async function uploadFile(file) {
    if (!file || state.rendering) return;
    showError("");
    el.dropzone.querySelector(".drop-title").textContent = `Đang đọc video "${file.name}"...`;
    const fd = new FormData();
    fd.append("video", file);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Tải video thất bại.");
      applyLoadedVideo(data);
    } catch (err) {
      showError(err.message || "Không thể nạp file video.");
    } finally {
      el.dropzone.querySelector(".drop-title").textContent = "Kéo thả video vào đây hoặc bấm để chọn";
      el.videoInput.value = "";
    }
  }

  async function startExport() {
    if (!state.video || state.rendering) return;
    state.rendering = true;
    showError("");
    el.exportBtn.disabled = true;
    el.exportBtn.textContent = "Đang xuất video...";
    el.progressPanel.hidden = false;
    el.progressFill.style.width = "3%";
    el.progressPct.textContent = "3%";
    el.progressText.textContent = "Đang khởi tạo...";

    try {
      const res = await fetch("/api/render", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_id: state.video.video_id,
          style: state.style,
          theme: state.theme,
          c1: state.c1,
          c2: state.c2,
          fps: state.fps,
          height: state.height,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Không bắt đầu được tiến trình xuất.");
      state.lastJobId = data.job_id;
      await pollJob(data.job_id);
    } catch (err) {
      showError(err.message || "Xuất video thất bại.");
    } finally {
      state.rendering = false;
      el.exportBtn.disabled = !state.video;
      el.exportBtn.textContent = "Xuất Video (.mp4)";
    }
  }

  async function pollJob(jobId) {
    while (true) {
      await new Promise((r) => setTimeout(r, 450));
      const res = await fetch(`/api/render/${jobId}`);
      const j = await res.json();
      const pct = Math.round((j.progress || 0) * 100);
      el.progressFill.style.width = `${pct}%`;
      el.progressPct.textContent = `${pct}%`;
      const eta = j.eta_sec != null && j.state === "processing" ? ` · Còn ~${j.eta_sec}s` : "";
      el.progressText.textContent = `${j.message || ""}${eta}`;

      if (j.state === "ready") {
        el.resultFileLabel.textContent = `${j.output_name} (${j.size_mb} MB)`;
        el.downloadBtn.href = j.download_url;
        el.downloadBtn.download = j.output_name;
        el.resultVideo.src = `${j.stream_url}?v=${Date.now()}`;
        el.resultVideo.load();
        showStageMode("result");
        return;
      }
      if (j.state === "error") {
        throw new Error(j.message || "Có lỗi khi render video.");
      }
    }
  }

  // Event bindings
  el.videoInput.addEventListener("change", (e) => uploadFile(e.target.files[0]));
  el.changeVideoBtn.addEventListener("click", () => {
    if (!state.rendering) el.videoInput.click();
  });

  ["dragenter", "dragover"].forEach((ev) => {
    el.dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      el.dropzone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    el.dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      el.dropzone.classList.remove("drag-over");
    });
  });
  el.dropzone.addEventListener("drop", (e) => uploadFile(e.dataTransfer.files[0]));

  el.timeSlider.addEventListener("input", () => {
    if (!state.video) return;
    state.timeSec = Number(el.timeSlider.value);
    el.timeReadout.textContent = `${fmtTime(state.timeSec)} / ${fmtTime(state.video.duration)}`;
    schedulePreview(110);
  });

  el.colorPrimary.addEventListener("input", () => {
    state.c1 = el.colorPrimary.value;
    syncSelectors();
    schedulePreview(140);
  });
  el.colorSecondary.addEventListener("input", () => {
    state.c2 = el.colorSecondary.value;
    syncSelectors();
    schedulePreview(140);
  });

  document.querySelectorAll("[data-fps]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.rendering) return;
      state.fps = Number(btn.dataset.fps);
      document.querySelectorAll("[data-fps]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
    });
  });

  document.querySelectorAll("[data-res]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.rendering) return;
      state.height = Number(btn.dataset.res);
      document.querySelectorAll("[data-res]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
    });
  });

  el.exportBtn.addEventListener("click", startExport);
  el.previewPlayFab.addEventListener("click", playPreviewClip);
  el.previewVideoBtn.addEventListener("click", playPreviewClip);

  el.backToEditBtn.addEventListener("click", () => {
    el.resultVideo.pause();
    showStageMode("preview");
    schedulePreview(0);
  });

  el.openFolderBtn.addEventListener("click", () => {
    if (state.lastJobId) fetch(`/api/open-folder/${state.lastJobId}`, { method: "POST" });
  });

  async function init() {
    const res = await fetch("/api/config");
    const cfg = await res.json();
    state.defaults = cfg.defaults || {};
    if (cfg.hardware && cfg.hardware.label) {
      el.hwBadge.textContent = cfg.hardware.label;
      el.hwBadge.classList.toggle("gpu", cfg.hardware.compute === "cuda" || cfg.hardware.encoder !== "libx264");
      el.hwBadge.hidden = false;
    }
    renderStyleCards(cfg.styles || []);
    renderThemeChips(cfg.themes || []);
    syncSelectors();
    if (cfg.preloaded) {
      applyLoadedVideo(cfg.preloaded);
    } else {
      showStageMode("empty");
    }
  }

  init().catch(() => showError("Không kết nối được máy chủ cục bộ."));
})();
