(() => {
  const CHUNK_SIZE = 8 * 1024 * 1024; // 8 MB chunks stay well under Cloudflare 100 MB cap
  const FALLBACK_THUMB =
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='44' height='44' viewBox='0 0 44 44'%3E%3Crect width='44' height='44' fill='%2322262e'/%3E%3Cpath d='M16 15l14 7-14 7z' fill='%23778090'/%3E%3C/svg%3E";

  const state = {
    jobId: null,
    media: null,
    mode: "auto",
    activeView: "preview",
    manualBoxes: [],
    detectedBoxes: [],
    dragging: false,
    dragStart: null,
    dragCurrent: null,
    eventSource: null,
    jobData: null,
    videoSide: "after",
    loadedVideoUrl: "",
    historyJobs: [],
    historyOpen: false,
  };

  const els = {
    appLayout: document.getElementById("appLayout"),
    historyToggle: document.getElementById("historyToggle"),
    historyCloseBtn: document.getElementById("historyCloseBtn"),
    historyCount: document.getElementById("historyCount"),
    historyList: document.getElementById("historyList"),
    newJobBtn: document.getElementById("newJobBtn"),
    copyUrlBtn: document.getElementById("copyUrlBtn"),
    runtimePill: document.getElementById("runtimePill"),
    themeToggle: document.getElementById("themeToggle"),
    themeLabel: document.getElementById("themeLabel"),
    mediaInput: document.getElementById("mediaInput"),
    dropzone: document.getElementById("dropzone"),
    replaceMediaBtn: document.getElementById("replaceMediaBtn"),
    previewStage: document.getElementById("previewStage"),
    previewImg: document.getElementById("previewImg"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    resultStage: document.getElementById("resultStage"),
    videoCompareBar: document.getElementById("videoCompareBar"),
    resultVideo: document.getElementById("resultVideo"),
    imageCompareWrap: document.getElementById("imageCompareWrap"),
    resultImgAfter: document.getElementById("resultImgAfter"),
    resultImgBefore: document.getElementById("resultImgBefore"),
    compareClip: document.getElementById("compareClip"),
    compareSlider: document.getElementById("compareSlider"),
    metaList: document.getElementById("metaList"),
    downloadBtn: document.getElementById("downloadBtn"),
    modeBtns: Array.from(document.querySelectorAll(".mode-btn")),
    tabBtns: Array.from(document.querySelectorAll(".view-tabs .tab-btn")),
    videoSideBtns: Array.from(document.querySelectorAll("[data-video-side]")),
    modeHelp: document.getElementById("modeHelp"),
    textField: document.getElementById("textField"),
    textPromptInput: document.getElementById("textPromptInput"),
    refField: document.getElementById("refField"),
    refInput: document.getElementById("refInput"),
    refThumb: document.getElementById("refThumb"),
    refName: document.getElementById("refName"),
    manualField: document.getElementById("manualField"),
    clearBoxesBtn: document.getElementById("clearBoxesBtn"),
    dilateRange: document.getElementById("dilateRange"),
    dilateVal: document.getElementById("dilateVal"),
    threshRange: document.getElementById("threshRange"),
    threshVal: document.getElementById("threshVal"),
    maskModeSelect: document.getElementById("maskModeSelect"),
    engineSelect: document.getElementById("engineSelect"),
    tuningSummary: document.getElementById("tuningSummary"),
    statusBox: document.getElementById("statusBox"),
    statusMessage: document.getElementById("statusMessage"),
    statusPct: document.getElementById("statusPct"),
    progressFill: document.getElementById("progressFill"),
    detectBtn: document.getElementById("detectBtn"),
    removeBtn: document.getElementById("removeBtn"),
  };

  const MODE_HELP = {
    auto: "Detects static overlays and brand marks automatically across frames.",
    text: "Matches exact on-screen text or semantic descriptions by similarity.",
    image: "Finds regions matching your cropped reference logo or watermark.",
    manual: "Drag directly on the preview frame to select watermark boxes.",
  };

  // --- Theme handling ---
  function currentMode() {
    const explicit = document.documentElement.dataset.mode;
    if (explicit === "dark" || explicit === "light") return explicit;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function syncThemeLabel() {
    els.themeLabel.textContent = currentMode() === "dark" ? "Light" : "Dark";
  }

  els.themeToggle.addEventListener("click", () => {
    const next = currentMode() === "dark" ? "light" : "dark";
    document.documentElement.dataset.mode = next;
    localStorage.setItem("byemark-mode", next);
    syncThemeLabel();
  });
  syncThemeLabel();

  // --- History Sidebar toggle ---
  function setHistoryOpen(open) {
    state.historyOpen = Boolean(open);
    els.appLayout.dataset.historyOpen = String(state.historyOpen);
    els.historyToggle.setAttribute("aria-expanded", String(state.historyOpen));
  }

  els.historyToggle.addEventListener("click", () => setHistoryOpen(!state.historyOpen));
  els.historyCloseBtn.addEventListener("click", () => setHistoryOpen(false));

  // --- URL helpers (/job/<id>) ---
  function getJobIdFromLocation() {
    const match = window.location.pathname.match(/^\/job\/([A-Za-z0-9_-]+)$/);
    if (match) return match[1];
    const params = new URLSearchParams(window.location.search);
    return params.get("job");
  }

  function pushJobUrl(jobId) {
    const target = jobId ? `/job/${encodeURIComponent(jobId)}` : "/";
    if (window.location.pathname !== target) {
      window.history.pushState({ jobId: jobId || null }, "", target);
    }
  }

  window.addEventListener("popstate", () => {
    const jid = getJobIdFromLocation();
    if (jid) {
      openJobById(jid, false);
    } else {
      resetToNewUpload(false);
    }
  });

  els.copyUrlBtn.addEventListener("click", async () => {
    if (!state.jobId) return;
    const url = `${window.location.origin}/job/${encodeURIComponent(state.jobId)}`;
    try {
      await navigator.clipboard.writeText(url);
      setStatus(`Copied job URL: /job/${state.jobId}`, state.jobData && state.jobData.status === "done" ? 100 : 0, "ok");
    } catch {
      setStatus(url, 0);
    }
  });

  function resetToNewUpload(updateUrl = true) {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    state.jobId = null;
    state.jobData = null;
    state.media = null;
    state.manualBoxes = [];
    state.detectedBoxes = [];
    state.loadedVideoUrl = "";
    els.dropzone.hidden = false;
    els.previewStage.hidden = true;
    els.resultStage.hidden = true;
    els.replaceMediaBtn.hidden = true;
    els.copyUrlBtn.hidden = true;
    els.downloadBtn.hidden = true;
    syncTabs();
    renderMeta();
    renderHistoryList();
    setStatus("Upload a file to begin.", 0, "neutral");
    setBusy(false);
    if (updateUrl) pushJobUrl(null);
  }

  els.newJobBtn.addEventListener("click", () => {
    resetToNewUpload(true);
    if (window.innerWidth < 960) setHistoryOpen(false);
  });

  // --- Health & History fetch ---
  fetch("/api/health")
    .then((r) => r.json())
    .then((data) => {
      els.runtimePill.textContent = data.cuda ? data.device : data.device || "CPU mode";
    })
    .catch(() => {
      els.runtimePill.textContent = "Offline";
    });

  function formatRelativeTime(tsSec) {
    if (!tsSec) return "";
    const diff = Math.max(0, Math.floor(Date.now() / 1000 - tsSec));
    if (diff < 60) return "now";
    if (diff < 3600) return `${Math.floor(diff / 60)}m`;
    if (diff < 86400) return `${Math.floor(diff / 3600)}h`;
    return `${Math.floor(diff / 86400)}d`;
  }

  function renderHistoryList() {
    const jobs = state.historyJobs || [];
    els.historyCount.textContent = String(jobs.length);

    if (!jobs.length) {
      els.historyList.innerHTML =
        `<p class="history-empty">No completed jobs yet. Jobs sync automatically to your terminal backup.</p>`;
      return;
    }

    els.historyList.innerHTML = "";
    jobs.forEach((job) => {
      const link = document.createElement("a");
      link.className = "history-item";
      link.href = `/job/${encodeURIComponent(job.job_id)}`;
      if (job.job_id === state.jobId) link.setAttribute("aria-current", "page");

      const img = document.createElement("img");
      img.className = "history-thumb";
      img.src = job.thumb_url || FALLBACK_THUMB;
      img.alt = "";
      img.onerror = () => {
        img.src = FALLBACK_THUMB;
      };

      const info = document.createElement("div");
      info.className = "history-info";

      const name = document.createElement("div");
      name.className = "history-name";
      name.textContent = job.filename || (job.media && job.media.filename) || job.job_id;
      name.title = name.textContent;

      const meta = document.createElement("div");
      meta.className = "history-meta";
      const tag = document.createElement("span");
      tag.className = "history-tag";
      tag.textContent = job.archived && !job.hydrated ? "backup" : job.status;
      const age = document.createElement("span");
      age.textContent = formatRelativeTime(job.created_at);
      meta.append(tag, age);

      info.append(name, meta);
      link.append(img, info);

      link.addEventListener("click", (e) => {
        e.preventDefault();
        openJobById(job.job_id, true);
        if (window.innerWidth < 960) setHistoryOpen(false);
      });

      els.historyList.appendChild(link);
    });
  }

  async function refreshHistory(autoOpenDesktop = false) {
    try {
      const res = await fetch("/api/jobs");
      if (!res.ok) return;
      const data = await res.json();
      state.historyJobs = data.jobs || [];
      renderHistoryList();
      if (autoOpenDesktop && state.historyJobs.length > 0 && window.innerWidth >= 1080) {
        setHistoryOpen(true);
      }
    } catch {
      // ignore offline
    }
  }

  // --- Open job by URL / sidebar click (auto-hydrates archived jobs from local terminal!) ---
  async function openJobById(jobId, updateUrl = true) {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    setBusy(true);
    setStatus(`Loading job ${jobId}`, 25, "neutral");

    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (!res.ok) throw new Error("Job not found");
      let job = await res.json();

      if (updateUrl) pushJobUrl(job.job_id);
      applyJobState(job);

      // If archived on terminal backup, ask Kaggle to hydrate original & cleaned on-demand!
      if (job.archived && !job.hydrated) {
        setStatus("Fetching archived media from local terminal...", 55, "neutral");
        const hRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/hydrate`, { method: "POST" });
        const hData = await hRes.json().catch(() => ({}));
        if (!hRes.ok) {
          throw new Error(hData.detail || "Could not load archived media from terminal");
        }
        job = hData;
        applyJobState(job);
      }

      if (job.status === "done" && job.output_url) {
        els.downloadBtn.href = job.download_url;
        els.downloadBtn.hidden = false;
        setView("result");
        setStatus(job.message || "Ready", 100, "ok");
      } else if (job.status === "processing") {
        attachJobStream(job.job_id);
      } else {
        setView("preview");
        setStatus(job.message || `Ready: ${job.filename}`, 0, "neutral");
      }
      refreshHistory(false);
    } catch (err) {
      setStatus(err.message || "Could not open job", 0, "error");
    } finally {
      setBusy(false);
    }
  }

  function applyJobState(job) {
    state.jobId = job.job_id;
    state.jobData = job;
    state.media = job.media;
    state.loadedVideoUrl = "";
    state.videoSide = "after";
    els.videoSideBtns.forEach((b) => b.setAttribute("aria-selected", String(b.dataset.videoSide === "after")));

    els.dropzone.hidden = true;
    els.replaceMediaBtn.hidden = false;
    els.copyUrlBtn.hidden = false;
    els.downloadBtn.hidden = !job.download_url;
    if (job.download_url) els.downloadBtn.href = job.download_url;

    syncTabs();
    renderMeta();
    renderHistoryList();
  }

  // --- Status helpers ---
  function setStatus(message, pct, tone = "neutral") {
    els.statusMessage.textContent = message;
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    els.statusPct.textContent = `${Math.round(clamped)}%`;
    els.progressFill.style.transform = `scaleX(${clamped / 100})`;
    els.statusBox.dataset.tone = tone;
  }

  function setBusy(busy) {
    const canOperate = Boolean(state.jobId && state.jobData && state.jobData.has_local_original);
    els.detectBtn.disabled = busy || !canOperate;
    els.removeBtn.disabled = busy || !canOperate;
  }

  // --- Mode switching ---
  function setMode(mode) {
    state.mode = mode;
    els.modeBtns.forEach((btn) => {
      btn.setAttribute("aria-pressed", String(btn.dataset.mode === mode));
    });
    els.modeHelp.textContent = MODE_HELP[mode] || "";
    els.textField.hidden = mode !== "text";
    els.refField.hidden = mode !== "image";
    els.manualField.hidden = mode !== "manual";
    drawCanvasOverlay();
  }

  els.modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  document.querySelectorAll(".chip-btn").forEach((chip) => {
    chip.addEventListener("click", () => {
      els.textPromptInput.value = chip.dataset.prompt || "";
      els.textPromptInput.focus();
    });
  });

  function updateTuningSummary() {
    els.dilateVal.textContent = `${els.dilateRange.value}px`;
    els.threshVal.textContent = Number(els.threshRange.value).toFixed(2);
    els.tuningSummary.textContent = `${els.dilateRange.value}px / ${els.maskModeSelect.value}`;
  }

  [els.dilateRange, els.threshRange, els.maskModeSelect].forEach((el) => {
    el.addEventListener("input", updateTuningSummary);
  });
  updateTuningSummary();

  // --- View tabs ---
  function setView(view) {
    state.activeView = view;
    els.tabBtns.forEach((btn) => {
      btn.setAttribute("aria-selected", String(btn.dataset.view === view));
    });

    if (!state.jobData) return;

    if (view === "result" && state.jobData.output_url) {
      els.previewStage.hidden = true;
      els.resultStage.hidden = false;
      renderResultView();
    } else {
      els.resultStage.hidden = true;
      els.previewStage.hidden = false;
      const src =
        view === "overlay" && state.jobData.overlay_url
          ? `${state.jobData.overlay_url}?t=${Date.now()}`
          : `${state.jobData.preview_url}?t=${Date.now()}`;
      if (state.jobData.preview_url || state.jobData.overlay_url) {
        els.previewImg.src = src;
      }
    }
  }

  els.tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!btn.disabled) setView(btn.dataset.view);
    });
  });

  function syncTabs() {
    const d = state.jobData;
    els.tabBtns.forEach((btn) => {
      const v = btn.dataset.view;
      if (v === "preview") btn.disabled = !d || !d.preview_url;
      if (v === "overlay") btn.disabled = !d || !d.overlay_url;
      if (v === "result") btn.disabled = !d || !d.output_url;
    });
  }

  // --- Metadata strip ---
  function renderMeta() {
    const m = state.media;
    if (!m) {
      els.metaList.innerHTML = `<span class="meta-item">No file loaded</span>`;
      return;
    }
    const items = [];
    if (m.width && m.height) items.push(`${m.width}x${m.height}`);
    if (m.kind === "video" && m.duration_sec) {
      items.push(`${Number(m.duration_sec).toFixed(1)}s @ ${Number(m.fps || 30).toFixed(0)}fps`);
    } else if (m.kind) {
      items.push(m.kind);
    }
    if (m.file_size) items.push(`${(m.file_size / (1024 * 1024)).toFixed(2)} MB`);
    if (m.has_audio) items.push("audio copy");
    if (state.jobData && state.jobData.mask_coverage_pct > 0) {
      items.push(`mask ${state.jobData.mask_coverage_pct.toFixed(2)}%`);
    }
    els.metaList.innerHTML = items.map((t) => `<span class="meta-item">${t}</span>`).join("");
  }

  // --- Chunked file upload ---
  async function uploadFile(file) {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }

    setBusy(true);
    els.downloadBtn.hidden = true;
    state.manualBoxes = [];
    state.detectedBoxes = [];

    try {
      const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
      setStatus(`Preparing ${file.name}`, 2);

      const initRes = await fetch("/api/upload/init", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: file.name, total_chunks: totalChunks }),
      });
      if (!initRes.ok) throw new Error("Failed to initialize upload");
      const initData = await initRes.json();
      const jobId = initData.job_id;

      for (let i = 0; i < totalChunks; i++) {
        const start = i * CHUNK_SIZE;
        const end = Math.min(file.size, start + CHUNK_SIZE);
        const slice = file.slice(start, end);
        const pct = ((i + 0.5) / totalChunks) * 90;
        setStatus(`Uploading chunk ${i + 1} of ${totalChunks}`, pct);

        const chunkRes = await fetch(`/api/upload/${jobId}/chunk/${i}`, {
          method: "PUT",
          body: slice,
        });
        if (!chunkRes.ok) throw new Error(`Chunk ${i + 1} failed`);
      }

      setStatus("Probing media and extracting preview", 95);
      const compRes = await fetch(`/api/upload/${jobId}/complete`, { method: "POST" });
      if (!compRes.ok) {
        const err = await compRes.json().catch(() => ({}));
        throw new Error(err.detail || "Upload assembly failed");
      }
      const data = await compRes.json();
      pushJobUrl(data.job_id);
      applyJobState(data);
      setView("preview");
      setStatus(`Ready: ${data.media.filename}`, 0, "neutral");
      setBusy(false);
      refreshHistory(false);
    } catch (err) {
      setStatus(err.message || "Upload failed", 0, "error");
      setBusy(false);
    }
  }

  // --- Dropzone events ---
  els.mediaInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) uploadFile(file);
  });

  els.replaceMediaBtn.addEventListener("click", () => {
    els.mediaInput.value = "";
    els.mediaInput.click();
  });

  ["dragenter", "dragover"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("is-dragover");
    });
  });

  els.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) uploadFile(file);
  });

  // --- Reference image upload ---
  els.refInput.addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    els.refName.textContent = file.name;
    els.refThumb.src = URL.createObjectURL(file);
    els.refThumb.hidden = false;

    if (!state.jobId) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch(`/api/jobs/${state.jobId}/reference`, { method: "POST", body: fd });
      if (!res.ok) throw new Error("Reference upload failed");
      state.jobData = await res.json();
      setStatus(`Reference image attached: ${file.name}`, 0);
    } catch (err) {
      setStatus(err.message, 0, "error");
    }
  });

  // --- Canvas manual box drawing & overlay sync ---
  function resizeCanvas() {
    const rect = els.previewImg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    els.overlayCanvas.width = Math.round(rect.width);
    els.overlayCanvas.height = Math.round(rect.height);
    drawCanvasOverlay();
  }

  els.previewImg.addEventListener("load", resizeCanvas);
  window.addEventListener("resize", resizeCanvas);

  function toImageCoords(clientX, clientY) {
    const rect = els.overlayCanvas.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const ry = Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    const mw = state.media ? state.media.width : rect.width;
    const mh = state.media ? state.media.height : rect.height;
    return { x: Math.round(rx * mw), y: Math.round(ry * mh) };
  }

  function drawCanvasOverlay() {
    const canvas = els.overlayCanvas;
    const ctx = canvas.getContext("2d");
    if (!ctx || !state.media) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const sx = canvas.width / Math.max(1, state.media.width);
    const sy = canvas.height / Math.max(1, state.media.height);
    const styles = getComputedStyle(document.documentElement);
    const strokeColor = styles.getPropertyValue("--color-overlay-box").trim() || "#6eb4f0";
    const fillColor = styles.getPropertyValue("--color-overlay-fill").trim() || "rgba(232,168,56,0.25)";

    const drawBox = (b) => {
      const x = b.x1 * sx;
      const y = b.y1 * sy;
      const w = (b.x2 - b.x1) * sx;
      const h = (b.y2 - b.y1) * sy;
      ctx.fillStyle = fillColor;
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);
    };

    if (state.activeView === "preview") {
      state.manualBoxes.forEach(drawBox);
    }

    if (state.dragging && state.dragStart && state.dragCurrent) {
      drawBox({
        x1: Math.min(state.dragStart.x, state.dragCurrent.x),
        y1: Math.min(state.dragStart.y, state.dragCurrent.y),
        x2: Math.max(state.dragStart.x, state.dragCurrent.x),
        y2: Math.max(state.dragStart.y, state.dragCurrent.y),
      });
    }
  }

  els.overlayCanvas.addEventListener("pointerdown", (e) => {
    if (!state.media || state.activeView !== "preview") return;
    if (state.mode !== "manual") setMode("manual");
    els.overlayCanvas.setPointerCapture(e.pointerId);
    state.dragging = true;
    state.dragStart = toImageCoords(e.clientX, e.clientY);
    state.dragCurrent = state.dragStart;
    drawCanvasOverlay();
  });

  els.overlayCanvas.addEventListener("pointermove", (e) => {
    if (!state.dragging) return;
    state.dragCurrent = toImageCoords(e.clientX, e.clientY);
    drawCanvasOverlay();
  });

  els.overlayCanvas.addEventListener("pointerup", () => {
    if (!state.dragging) return;
    state.dragging = false;
    if (state.dragStart && state.dragCurrent) {
      const x1 = Math.min(state.dragStart.x, state.dragCurrent.x);
      const y1 = Math.min(state.dragStart.y, state.dragCurrent.y);
      const x2 = Math.max(state.dragStart.x, state.dragCurrent.x);
      const y2 = Math.max(state.dragStart.y, state.dragCurrent.y);
      if (x2 - x1 > 6 && y2 - y1 > 6) {
        state.manualBoxes.push({ x1, y1, x2, y2, score: 1.0, label: "watermark", source: "manual" });
        setStatus(`Selected ${state.manualBoxes.length} manual box(es)`, 0);
      }
    }
    state.dragStart = null;
    state.dragCurrent = null;
    drawCanvasOverlay();
  });

  els.clearBoxesBtn.addEventListener("click", () => {
    state.manualBoxes = [];
    drawCanvasOverlay();
    setStatus("Cleared manual selection", 0);
  });

  function buildRequestPayload() {
    return {
      mode: state.mode,
      text_prompt: els.textPromptInput.value.trim(),
      manual_boxes: state.manualBoxes,
      mask_mode: els.maskModeSelect.value,
      engine: els.engineSelect.value,
      dilate_px: Number(els.dilateRange.value),
      similarity_threshold: Number(els.threshRange.value),
    };
  }

  async function ensureReferenceAttached() {
    if (state.mode !== "image" || !state.jobId) return;
    if (state.jobData && state.jobData.has_reference) return;
    const file = els.refInput.files && els.refInput.files[0];
    if (!file) throw new Error("Choose a reference watermark image first");
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`/api/jobs/${state.jobId}/reference`, { method: "POST", body: fd });
    if (!res.ok) throw new Error("Failed to upload reference image");
    state.jobData = await res.json();
  }

  // --- Stage 1 + 2 preview ---
  els.detectBtn.addEventListener("click", async () => {
    if (!state.jobId) return;
    setBusy(true);
    setStatus("Detecting watermark and building mask", 20);
    try {
      await ensureReferenceAttached();
      const res = await fetch(`/api/jobs/${state.jobId}/detect`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildRequestPayload()),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Detection failed");
      state.jobData = data;
      state.detectedBoxes = (data.detection && data.detection.boxes) || [];
      syncTabs();
      renderMeta();
      if (data.overlay_url) setView("overlay");
      const count = state.detectedBoxes.length;
      const topScore = count ? ` (score ${state.detectedBoxes[0].score.toFixed(2)})` : "";
      setStatus(
        count ? `Mask ready: ${count} region(s)${topScore}` : "No watermark matched; try text, image, or draw a box",
        100,
        count ? "ok" : "error"
      );
    } catch (err) {
      setStatus(err.message || "Detection failed", 0, "error");
    } finally {
      setBusy(false);
    }
  });

  function attachJobStream(jobId) {
    if (state.eventSource) state.eventSource.close();
    const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
    state.eventSource = es;

    es.addEventListener("state", (evt) => {
      const job = JSON.parse(evt.data);
      state.jobData = job;
      renderMeta();
      syncTabs();

      if (job.status === "done") {
        es.close();
        state.eventSource = null;
        state.loadedVideoUrl = "";
        setStatus(job.message || "Completed", 100, "ok");
        els.downloadBtn.href = job.download_url;
        els.downloadBtn.hidden = false;
        setView("result");
        setBusy(false);
        refreshHistory(false);
      } else if (job.status === "error") {
        es.close();
        state.eventSource = null;
        setStatus(job.error || "Processing failed", 0, "error");
        setBusy(false);
        refreshHistory(false);
      } else {
        setStatus(job.message || "Processing", job.progress, "neutral");
      }
    });
  }

  // --- Full processing with SSE stream ---
  els.removeBtn.addEventListener("click", async () => {
    if (!state.jobId) return;
    setBusy(true);
    setStatus("Starting watermark removal", 5);

    try {
      await ensureReferenceAttached();
      const res = await fetch(`/api/jobs/${state.jobId}/process`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildRequestPayload()),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not start processing");
      state.jobData = data;
      attachJobStream(state.jobId);
    } catch (err) {
      setStatus(err.message || "Processing failed", 0, "error");
      setBusy(false);
    }
  });

  // --- Result view comparator ---
  function renderResultView() {
    const d = state.jobData;
    if (!d || !d.output_url || !state.media) return;
    const isVideo = state.media.kind === "video";

    els.videoCompareBar.hidden = !isVideo || !d.input_url;
    els.resultVideo.hidden = !isVideo;
    els.imageCompareWrap.hidden = isVideo;
    els.compareSlider.hidden = isVideo;

    if (isVideo) {
      const baseUrl = state.videoSide === "before" && d.input_url ? d.input_url : d.output_url;
      if (d.preview_url) els.resultVideo.poster = d.preview_url;
      if (state.loadedVideoUrl !== baseUrl) {
        const prevTime = els.resultVideo.currentTime || 0;
        const wasPlaying = !els.resultVideo.paused && !els.resultVideo.ended;
        state.loadedVideoUrl = baseUrl;
        els.resultVideo.src = `${baseUrl}?v=${encodeURIComponent(d.job_id)}_${state.videoSide}`;
        els.resultVideo.load();
        els.resultVideo.onloadedmetadata = () => {
          if (prevTime > 0 && prevTime < els.resultVideo.duration) {
            els.resultVideo.currentTime = prevTime;
          }
          if (wasPlaying) els.resultVideo.play().catch(() => {});
        };
      }
    } else {
      els.resultImgBefore.src = `${d.input_url || d.output_url}?v=${encodeURIComponent(d.job_id)}`;
      els.resultImgAfter.src = `${d.output_url}?v=${encodeURIComponent(d.job_id)}`;
      updateSplit(els.compareSlider.value);
    }
  }

  els.videoSideBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.videoSide = btn.dataset.videoSide;
      els.videoSideBtns.forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
      renderResultView();
    });
  });

  function updateSplit(pct) {
    els.compareClip.style.clipPath = `inset(0 ${100 - Number(pct)}% 0 0)`;
  }

  els.compareSlider.addEventListener("input", (e) => updateSplit(e.target.value));

  // --- Initial boot: load history + open /job/<id> if present in URL ---
  refreshHistory(true).then(() => {
    const initialJobId = getJobIdFromLocation();
    if (initialJobId) {
      openJobById(initialJobId, false);
    }
  });
})();
