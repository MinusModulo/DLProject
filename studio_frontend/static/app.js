const state = {
  projectId: null,
  songs: {},
  selection: {
    A_cut: null,
    B_cut: null,
    A_pre_seconds: 12,
    B_post_seconds: 12,
    extra_gap_seconds: 0,
    left_prompt_seconds: 2,
    right_prompt_seconds: 2,
  },
  selectedCutIds: { A: null, B: null },
  dragging: null,
  views: { A: { start: 0, end: 0 }, B: { start: 0, end: 0 } },
  lastSnap: null,
  stopTargets: { A: null, B: null },
};

const $ = (id) => document.getElementById(id);

function setStatus(text) {
  $("statusText").textContent = text;
}

function fmt(t) {
  return Number.isFinite(Number(t)) ? `${Number(t).toFixed(3)}s` : "--";
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function normalizeLabel(value) {
  const text = String(value ?? "").trim();
  if (!text || text.toLowerCase() === "v10 boundary") return "boundary";
  return text;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || data.message || res.statusText);
  return data;
}

function selectionKey(song) {
  return song === "A" ? "A_cut" : "B_cut";
}

function cutsFor(song) {
  const cuts = state.songs[song]?.cuts;
  if (!Array.isArray(cuts)) {
    if (state.songs[song]) state.songs[song].cuts = [];
    return state.songs[song]?.cuts || [];
  }
  return cuts;
}

function selectedCut(song) {
  const id = state.selectedCutIds[song];
  return cutsFor(song).find((cut) => cut.id === id) || null;
}

function nearestCutToTime(song, time) {
  let best = null;
  let bestDist = Infinity;
  for (const cut of cutsFor(song)) {
    const dist = Math.abs(Number(cut.time) - Number(time));
    if (dist < bestDist) {
      best = cut;
      bestDist = dist;
    }
  }
  return best;
}

function normalizeClientCuts(song) {
  const seen = new Set();
  const duration = songDuration(song);
  const role = song === "A" ? "A_out" : "B_in";
  const normalized = [];
  for (const cut of cutsFor(song)) {
    const t = clamp(Number(cut.time ?? cut.cut_time), 0, duration || Number.MAX_SAFE_INTEGER);
    if (!Number.isFinite(t)) continue;
    const fallbackId = `${song}_manual_${Math.round(t * 1000)}_${normalized.length}`;
    let id = String(cut.id || fallbackId);
    if (seen.has(id)) id = `${id}_${normalized.length}`;
    seen.add(id);
    const manual = Boolean(cut.manual);
    const defaultStart = song === "A" ? Math.max(0, t - 8) : t;
    const defaultEnd = song === "A" ? t : Math.min(duration || t + 8, t + 8);
    normalized.push({
      ...cut,
      id,
      song,
      role,
      time: t,
      cut_time: t,
      score: Number(cut.score || 0),
      label: normalizeLabel(cut.label || cut.structure_label || (manual ? "manual" : "boundary")),
      selector: cut.selector || (manual ? "studio_manual" : "v10_lightconv"),
      manual,
      phrase_start: Number.isFinite(Number(cut.phrase_start)) ? Number(cut.phrase_start) : defaultStart,
      phrase_end: Number.isFinite(Number(cut.phrase_end)) ? Number(cut.phrase_end) : defaultEnd,
    });
  }
  normalized.sort((a, b) => a.time - b.time);
  if (state.songs[song]) state.songs[song].cuts = normalized;
}

function initializeCutSelection(song) {
  normalizeClientCuts(song);
  const cuts = cutsFor(song);
  const key = selectionKey(song);
  let selected = selectedCut(song);
  if (!selected && Number.isFinite(Number(state.selection[key]))) {
    selected = nearestCutToTime(song, state.selection[key]);
  }
  if (!selected && cuts.length) selected = cuts[0];
  state.selectedCutIds[song] = selected?.id || null;
  if (selected) state.selection[key] = selected.time;
}

function sortCutsKeepSelection(song) {
  const id = state.selectedCutIds[song];
  normalizeClientCuts(song);
  state.selectedCutIds[song] = cutsFor(song).some((cut) => cut.id === id) ? id : cutsFor(song)[0]?.id || null;
}

$("uploadBtn").onclick = async () => {
  try {
    const form = new FormData();
    if (state.projectId) form.append("project_id", state.projectId);
    if ($("songA").files[0]) form.append("song_a", $("songA").files[0]);
    if ($("songB").files[0]) form.append("song_b", $("songB").files[0]);
    setStatus("Uploading");
    const data = await fetch("/api/upload", { method: "POST", body: form }).then((r) => r.json());
    if (data.error) throw new Error(data.error);
    state.projectId = data.project_id;
    $("projectLabel").textContent = state.projectId;
    $("analyzeBtn").disabled = false;
    setStatus("Uploaded");
  } catch (err) {
    setStatus(`Error: ${err.message}`);
  }
};

$("analyzeBtn").onclick = async () => {
  if (!state.projectId) return;
  try {
    setStatus("Queued boundary analysis");
    const job = await api("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project_id: state.projectId, device: "cuda" }),
    });
    pollJob(job.job_id, "boundary analysis complete", async () => {
      await loadProject();
    });
  } catch (err) {
    setStatus(`Error: ${err.message}`);
  }
};

function pollJob(jobId, doneText = "Job complete", onDone = null) {
  const timer = setInterval(async () => {
    try {
      const job = await api(`/api/jobs/${jobId}`);
      setStatus(job.message || job.status);
      if (job.status === "done") {
        clearInterval(timer);
        if (onDone) await onDone(job);
        updateSpliceState();
        setStatus(doneText);
      }
      if (job.status === "error") {
        clearInterval(timer);
        console.error(job.traceback);
        updateSpliceState();
        setStatus(`Error: ${job.message}`);
      }
    } catch (err) {
      clearInterval(timer);
      updateSpliceState();
      setStatus(`Error: ${err.message}`);
    }
  }, 1500);
}

async function loadProject() {
  const data = await api(`/api/projects/${state.projectId}`);
  state.songs = data.songs || {};
  Object.assign(state.selection, data.project.selection || {});
  bindTrackAudio("A");
  bindTrackAudio("B");
  initializeCutSelection("A");
  initializeCutSelection("B");
  $("aPre").value = state.selection.A_pre_seconds ?? 12;
  $("bPost").value = state.selection.B_post_seconds ?? 12;
  $("gap").value = state.selection.extra_gap_seconds ?? 0;
  $("leftPrompt").value = state.selection.left_prompt_seconds ?? 2;
  $("rightPrompt").value = state.selection.right_prompt_seconds ?? 2;
  resetView("A", false);
  resetView("B", false);
  renderAll();
  renderCutLists();
  renderStems();
  renderGenerated(data.project?.last_aa_generation || null);
  updateSpliceState();
}

function bindTrackAudio(song) {
  const audio = audioFor(song);
  const info = state.songs[song] || {};
  const vocalUrl = info.stems?.vocals || "";
  const originalUrl = info.audio_url || "";
  const src = originalUrl;
  if (!audio || !src) return;
  audio.src = src;
  audio.dataset.vocalUrl = vocalUrl;
  audio.dataset.originalUrl = originalUrl;
  audio.dataset.sourceKind = "original";
}

function songDuration(song) {
  return Number(state.songs[song]?.waveform?.duration || 0);
}

function ensureView(song) {
  const total = songDuration(song);
  const v = state.views[song];
  if (total <= 0) {
    v.start = 0;
    v.end = 0;
    return;
  }
  if (!Number.isFinite(v.end) || v.end <= v.start) {
    v.start = 0;
    v.end = total;
  }
  setViewRange(song, v.start, v.end, false);
}

function resetView(song, redraw = true) {
  const total = songDuration(song);
  state.views[song].start = 0;
  state.views[song].end = Math.max(0, total);
  updateZoomInfo(song);
  if (redraw) renderAll();
}

function viewSpan(song) {
  const v = state.views[song];
  return Math.max(0.001, v.end - v.start);
}

function setViewRange(song, start, end, redraw = true) {
  const total = songDuration(song);
  const v = state.views[song];
  if (total <= 0) return;
  const minSpan = Math.min(0.5, total);
  const span = clamp(end - start, minSpan, total);
  let nextStart = start;
  if (nextStart < 0) nextStart = 0;
  if (nextStart + span > total) nextStart = total - span;
  v.start = clamp(nextStart, 0, Math.max(0, total - span));
  v.end = v.start + span;
  updateZoomInfo(song);
  if (redraw) renderAll();
}

function timeVisible(song, time) {
  const v = state.views[song];
  const t = Number(time);
  return Number.isFinite(t) && t >= v.start && t <= v.end;
}

function timeToX(song, rect, time) {
  const v = state.views[song];
  return ((Number(time) - v.start) / viewSpan(song)) * rect.width;
}

function xToTime(song, canvas, x) {
  const r = canvas.getBoundingClientRect();
  const v = state.views[song];
  return clamp(v.start + (x / Math.max(1, r.width)) * viewSpan(song), 0, songDuration(song));
}

function eventX(canvas, ev) {
  return ev.clientX - canvas.getBoundingClientRect().left;
}

function updateZoomInfo(song) {
  const el = $(song === "A" ? "zoomA" : "zoomB");
  if (!el) return;
  const total = songDuration(song);
  if (total <= 0) {
    el.textContent = "Wheel zoom, Shift/right-drag pan, double-click reset";
    return;
  }
  const v = state.views[song];
  el.textContent = `View ${fmt(v.start)} - ${fmt(v.end)} (${viewSpan(song).toFixed(2)}s), wheel zoom, Shift/right-drag pan`;
}

function markerTimes(song) {
  const analysis = state.songs[song]?.analysis || {};
  const cuts = cutsFor(song).map((cut) => cut.time);
  return [
    ...(analysis.segments || []).flatMap((segment) => [segment.start, segment.end]),
    ...cuts,
  ]
    .map(Number)
    .filter(Number.isFinite)
    .sort((a, b) => a - b);
}

function snapTime(song, time) {
  const mode = $("snapMode").value;
  const analysis = state.songs[song]?.analysis || {};
  let values = [];
  if (mode === "beat") values = analysis.beats || [];
  else if (mode === "downbeat") values = analysis.downbeats || [];
  else if (mode === "segment") values = (analysis.segments || []).flatMap((segment) => [segment.start, segment.end]);
  const clamped = clamp(Number(time) || 0, 0, songDuration(song));
  state.lastSnap = null;
  if (mode === "none") {
    updateSnapReadout();
    return clamped;
  }
  if (!values.length) {
    state.lastSnap = { song, mode, hit: false, text: `No ${mode} markers from analysis` };
    updateSnapReadout();
    return clamped;
  }
  let best = clamped;
  let dist = Infinity;
  for (const value of values) {
    const d = Math.abs(Number(value) - clamped);
    if (d < dist) {
      best = Number(value);
      dist = d;
    }
  }
  const tol = mode === "beat" ? 0.35 : mode === "downbeat" ? 0.7 : 0.8;
  const hit = dist <= tol;
  state.lastSnap = { song, mode, hit, text: hit ? `${song} snapped to ${mode} ${fmt(best)}` : `${song} no ${mode} within ${tol.toFixed(2)}s` };
  updateSnapReadout();
  return hit ? best : clamped;
}

function updateSnapReadout() {
  const mode = $("snapMode").value;
  $("snapReadout").textContent = state.lastSnap?.text || (mode === "none" ? "Snap off" : `Snap: ${mode}`);
  $("snapReadout").className = `snap-readout ${state.lastSnap?.hit ? "snap-hit" : ""}`;
}

$("snapMode").addEventListener("change", () => {
  state.lastSnap = null;
  updateSnapReadout();
});

function nextMarker(song, from) {
  return markerTimes(song).find((t) => t > Number(from) + 0.05) ?? null;
}

function refreshStopTarget(song) {
  const audio = audioFor(song);
  if (!$("stopAtNext").checked || audio.paused) {
    if (!$("stopAtNext").checked) state.stopTargets[song] = null;
    return;
  }
  state.stopTargets[song] = nextMarker(song, audio.currentTime);
}

$("stopAtNext").addEventListener("change", () => {
  for (const song of ["A", "B"]) {
    if ($("stopAtNext").checked) refreshStopTarget(song);
    else state.stopTargets[song] = null;
  }
});

function audioFor(song) {
  return $(song === "A" ? "audioA" : "audioB");
}

function seekAudio(song, time, options = {}) {
  const audio = audioFor(song);
  const duration = songDuration(song) || 1e9;
  const target = clamp(Number(time) || 0, 0, duration);
  const play = Boolean(options.play);
  state.stopTargets[song] = null;
  const apply = () => {
    audio.currentTime = target;
    renderAll();
    if (play) {
      const started = audio.play();
      if (started?.catch) started.catch((err) => setStatus(`Playback blocked: ${err.message}`));
    }
  };
  if (audio.readyState === 0) {
    audio.addEventListener("loadedmetadata", apply, { once: true });
    audio.load();
  } else {
    apply();
  }
}

for (const [song, audio] of [
  ["A", $("audioA")],
  ["B", $("audioB")],
]) {
  audio.addEventListener("play", () => refreshStopTarget(song));
  audio.addEventListener("seeked", () => refreshStopTarget(song));
  audio.addEventListener("timeupdate", () => {
    const target = state.stopTargets[song];
    if (target != null && audio.currentTime >= target - 0.025) {
      audio.pause();
      audio.currentTime = target;
      state.stopTargets[song] = null;
    }
    renderAll();
  });
}

function renderAll() {
  renderWave("A", $("waveA"));
  renderWave("B", $("waveB"));
  $("timeA").textContent = fmt(state.selection.A_cut);
  $("timeB").textContent = fmt(state.selection.B_cut);
  updateZoomInfo("A");
  updateZoomInfo("B");
}

function renderWave(song, canvas) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, rect.width, rect.height);
  ctx.fillStyle = "#111827";
  ctx.fillRect(0, 0, rect.width, rect.height);
  const data = state.songs[song];
  if (!data) {
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText("Upload and run v10 analysis to show waveform", 18, 30);
    return;
  }
  ensureView(song);
  drawSegments(ctx, rect, data, song);
  drawBeats(ctx, rect, data, song);
  drawWaveform(ctx, rect, data, song);
  for (const cut of cutsFor(song)) {
    const active = cut.id === state.selectedCutIds[song];
    drawMarker(ctx, rect, song, cut.time, active ? "#fde047" : "#22c55e", active ? 3 : 1.5, active ? (song === "A" ? "A out" : "B in") : cut.label || "cut");
  }
  const activeTime = state.selection[selectionKey(song)];
  if (!selectedCut(song)) drawMarker(ctx, rect, song, activeTime, "#fde047", 3, song === "A" ? "A out" : "B in");
  drawMarker(ctx, rect, song, audioFor(song).currentTime, "#ef4444", 2, "play");
}

function drawSegments(ctx, rect, data, song) {
  const colors = ["rgba(30,41,59,.58)", "rgba(19,78,74,.54)", "rgba(59,47,31,.48)", "rgba(63,29,45,.48)"];
  (data.analysis?.segments || []).forEach((segment, index) => {
    const x0 = timeToX(song, rect, segment.start);
    const x1 = timeToX(song, rect, segment.end);
    if (x1 < 0 || x0 > rect.width) return;
    ctx.fillStyle = colors[index % colors.length];
    ctx.fillRect(Math.max(0, x0), 0, Math.max(1, Math.min(rect.width, x1) - Math.max(0, x0)), rect.height);
    if (x1 - x0 > 48) {
      ctx.fillStyle = "#dbeafe";
      ctx.font = "12px Segoe UI";
      ctx.fillText(segment.label || "", Math.max(5, x0 + 5), 18 + (index % 3) * 16);
    }
  });
}

function drawBeats(ctx, rect, data, song) {
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(148,163,184,.25)";
  for (const t of data.analysis?.beats || []) drawLine(ctx, rect, song, t);
  ctx.strokeStyle = "rgba(251,146,60,.85)";
  ctx.lineWidth = 1.5;
  for (const t of data.analysis?.downbeats || []) drawLine(ctx, rect, song, t);
}

function drawLine(ctx, rect, song, t) {
  if (!timeVisible(song, t)) return;
  const x = Math.round(timeToX(song, rect, t)) + 0.5;
  if (x < 0 || x > rect.width) return;
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(x, rect.height);
  ctx.stroke();
}

function drawWaveform(ctx, rect, data, song) {
  const peaks = data.waveform.peaks || [];
  const duration = data.waveform.duration || songDuration(song);
  const mid = rect.height * 0.58;
  ctx.strokeStyle = "#e5edf8";
  ctx.lineWidth = 1;
  if (!peaks.length || !duration) return;
  for (let x = 0; x < rect.width; x += 1) {
    const fakeCanvas = { getBoundingClientRect: () => rect };
    const t0 = xToTime(song, fakeCanvas, x);
    const t1 = xToTime(song, fakeCanvas, x + 1);
    const i0 = Math.max(0, Math.floor((t0 / duration) * peaks.length));
    const i1 = Math.min(peaks.length - 1, Math.ceil((t1 / duration) * peaks.length));
    let p = 0;
    for (let i = i0; i <= i1; i += 1) p = Math.max(p, peaks[i] || 0);
    const h = Math.max(1, p * rect.height * 0.3);
    ctx.beginPath();
    ctx.moveTo(x + 0.5, mid - h);
    ctx.lineTo(x + 0.5, mid + h);
    ctx.stroke();
  }
}

function drawMarker(ctx, rect, song, time, color, width, label) {
  if (!Number.isFinite(Number(time)) || !songDuration(song) || !timeVisible(song, time)) return;
  const x = Math.max(0, Math.min(rect.width, timeToX(song, rect, time)));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(x, rect.height);
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.font = "12px Segoe UI";
  const text = `${label} ${fmt(time)}`;
  const tx = Math.min(rect.width - ctx.measureText(text).width - 8, x + 4);
  ctx.fillText(text, Math.max(4, tx), rect.height - 12);
}

function activePointTime(song) {
  return state.selection[selectionKey(song)];
}

function nearestCutAtPointer(song, canvas, ev) {
  const rect = canvas.getBoundingClientRect();
  const pointerX = eventX(canvas, ev);
  let best = null;
  let bestDist = Infinity;
  for (const cut of cutsFor(song)) {
    if (!timeVisible(song, cut.time)) continue;
    const dist = Math.abs(timeToX(song, rect, cut.time) - pointerX);
    if (dist <= 12 && dist < bestDist) {
      best = cut;
      bestDist = dist;
    }
  }
  if (best) return best;
  const t = activePointTime(song);
  if (!Number.isFinite(Number(t)) || !timeVisible(song, t)) return null;
  const dist = Math.abs(timeToX(song, rect, t) - pointerX);
  return dist <= 12 ? { id: null, time: Number(t) } : null;
}

function updateSelectedCutTime(song, time) {
  let cut = selectedCut(song);
  if (!cut) {
    cut = nearestCutToTime(song, state.selection[selectionKey(song)]);
    if (cut) state.selectedCutIds[song] = cut.id;
  }
  const t = snapTime(song, time);
  if (cut) {
    cut.time = t;
    cut.cut_time = t;
    cut.manual = true;
    cut.selector = "studio_manual";
    cut.label = cut.label || "manual";
    if (song === "A") {
      cut.phrase_start = Math.max(0, t - 8);
      cut.phrase_end = t;
    } else {
      cut.phrase_start = t;
      cut.phrase_end = Math.min(songDuration(song) || t + 8, t + 8);
    }
    state.selection[selectionKey(song)] = t;
    sortCutsKeepSelection(song);
  } else {
    state.selection[selectionKey(song)] = t;
  }
  renderAll();
  renderCutLists();
  updateSpliceState();
}

function beginDrag(song, canvas, ev) {
  if (!state.songs[song]) return;
  canvas.setPointerCapture?.(ev.pointerId);
  const x = eventX(canvas, ev);
  const t = xToTime(song, canvas, x);
  if (ev.shiftKey || ev.button === 1 || ev.button === 2) {
    state.dragging = { song, mode: "pan", startX: x, startStart: state.views[song].start, startEnd: state.views[song].end };
  } else {
    const hitCut = nearestCutAtPointer(song, canvas, ev);
    if (hitCut) {
      if (hitCut.id) {
        state.selectedCutIds[song] = hitCut.id;
        state.selection[selectionKey(song)] = hitCut.time;
      }
      state.dragging = { song, mode: "cut" };
      updateSelectedCutTime(song, t);
    } else {
      const audio = audioFor(song);
      state.dragging = { song, mode: "playhead", wasPlaying: !audio.paused };
      seekAudio(song, t, { play: !audio.paused });
    }
  }
  ev.preventDefault();
}

function moveDrag(song, canvas, ev) {
  const drag = state.dragging;
  if (!drag || drag.song !== song) return;
  const x = eventX(canvas, ev);
  if (drag.mode === "cut") {
    updateSelectedCutTime(song, xToTime(song, canvas, x));
  } else if (drag.mode === "playhead") {
    seekAudio(song, xToTime(song, canvas, x), { play: drag.wasPlaying });
  } else if (drag.mode === "pan") {
    const dx = x - drag.startX;
    const delta = (-dx / Math.max(1, canvas.getBoundingClientRect().width)) * viewSpan(song);
    setViewRange(song, drag.startStart + delta, drag.startEnd + delta);
  }
  ev.preventDefault();
}

function endDrag() {
  const drag = state.dragging;
  state.dragging = null;
  if (drag?.mode === "cut") saveCutCandidates(drag.song);
}

function onWheel(song, canvas, ev) {
  if (!state.songs[song]) return;
  ev.preventDefault();
  ensureView(song);
  const span = viewSpan(song);
  if (ev.shiftKey || Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) {
    const delta = ev.shiftKey ? ev.deltaY : ev.deltaX;
    setViewRange(song, state.views[song].start + delta * span * 0.0015, state.views[song].end + delta * span * 0.0015);
    return;
  }
  const x = eventX(canvas, ev);
  const anchor = xToTime(song, canvas, x);
  const ratio = clamp((anchor - state.views[song].start) / span, 0, 1);
  const zoom = Math.exp(ev.deltaY * 0.0012);
  const total = songDuration(song);
  const newSpan = clamp(span * zoom, Math.min(0.5, total), total);
  const start = anchor - ratio * newSpan;
  setViewRange(song, start, start + newSpan);
}

for (const [song, canvas] of [
  ["A", $("waveA")],
  ["B", $("waveB")],
]) {
  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
  canvas.addEventListener("pointerdown", (ev) => beginDrag(song, canvas, ev));
  canvas.addEventListener("pointermove", (ev) => moveDrag(song, canvas, ev));
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("wheel", (ev) => onWheel(song, canvas, ev), { passive: false });
  canvas.addEventListener("dblclick", () => resetView(song));
}

window.addEventListener("mouseup", endDrag);
window.addEventListener("resize", renderAll);

function setActivePointFromCut(song, cutId) {
  state.selectedCutIds[song] = cutId;
  const cut = selectedCut(song);
  if (cut) state.selection[selectionKey(song)] = cut.time;
  renderAll();
  renderCutLists();
  updateSpliceState();
}

function updateSpliceState() {
  $("generateBtn").disabled = !(state.projectId && state.selection.A_cut != null && state.selection.B_cut != null);
}

async function saveSelection() {
  if (!state.projectId) return;
  state.selection.A_pre_seconds = Number($("aPre").value || 12);
  state.selection.B_post_seconds = Number($("bPost").value || 12);
  state.selection.extra_gap_seconds = Number($("gap").value || 0);
  state.selection.left_prompt_seconds = Number($("leftPrompt").value || 2);
  state.selection.right_prompt_seconds = Number($("rightPrompt").value || 2);
  await api("/api/selection", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project_id: state.projectId, ...state.selection }),
  });
}

async function saveCutCandidates(song) {
  if (!state.projectId || !state.songs[song]) return;
  try {
    normalizeClientCuts(song);
    const data = await api("/api/cuts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        project_id: state.projectId,
        song,
        selected_id: state.selectedCutIds[song],
        cuts: cutsFor(song),
      }),
    });
    if (state.songs[song]) state.songs[song].cuts = data.cuts || [];
    Object.assign(state.selection, data.project?.selection || {});
    state.selectedCutIds[song] = data.selected_id || state.songs[song]?.cuts?.[0]?.id || null;
    initializeCutSelection(song);
    renderAll();
    renderCutLists();
    updateSpliceState();
    setStatus(`Saved Song ${song} candidates`);
  } catch (err) {
    setStatus(`Save cuts failed: ${err.message}`);
  }
}

function addCut(song) {
  if (!state.songs[song]) return;
  const audio = audioFor(song);
  const fallback = Number(state.selection[selectionKey(song)]) || 0;
  const time = snapTime(song, Number.isFinite(audio.currentTime) ? audio.currentTime : fallback);
  const id = `${song}_manual_${Date.now()}`;
  const duration = songDuration(song);
  const cut = {
    id,
    song,
    role: song === "A" ? "A_out" : "B_in",
    time,
    cut_time: time,
    score: 1,
    label: "manual",
    selector: "studio_manual",
    manual: true,
    phrase_start: song === "A" ? Math.max(0, time - 8) : time,
    phrase_end: song === "A" ? time : Math.min(duration || time + 8, time + 8),
    raw: {},
  };
  cutsFor(song).push(cut);
  state.selectedCutIds[song] = id;
  state.selection[selectionKey(song)] = time;
  sortCutsKeepSelection(song);
  renderAll();
  renderCutLists();
  updateSpliceState();
  saveCutCandidates(song);
}

function deleteSelectedCut(song) {
  const id = state.selectedCutIds[song];
  if (!id || !state.songs[song]) return;
  state.songs[song].cuts = cutsFor(song).filter((cut) => cut.id !== id);
  state.selectedCutIds[song] = cutsFor(song)[0]?.id || null;
  const cut = selectedCut(song);
  state.selection[selectionKey(song)] = cut ? cut.time : null;
  renderAll();
  renderCutLists();
  updateSpliceState();
  saveCutCandidates(song);
}

$("addCutA").onclick = () => addCut("A");
$("addCutB").onclick = () => addCut("B");
$("deleteCutA").onclick = () => deleteSelectedCut("A");
$("deleteCutB").onclick = () => deleteSelectedCut("B");

for (const id of ["aPre", "bPost", "gap", "leftPrompt", "rightPrompt"]) {
  $(id).addEventListener("change", saveSelection);
}

$("generateBtn").onclick = async () => {
  try {
    $("generateBtn").disabled = true;
    setStatus("Starting AnyAccomp generation");
    await saveSelection();
    await saveCutCandidates("A");
    await saveCutCandidates("B");
    const job = await api("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project_id: state.projectId, ...state.selection }),
    });
    pollJob(job.job_id, "AnyAccomp generation complete", async (doneJob) => {
      renderGenerated(doneJob.result);
    });
  } catch (err) {
    updateSpliceState();
    setStatus(`Generation failed: ${err.message}`);
  }
};

function renderCutLists() {
  renderCutList("A");
  renderCutList("B");
}

function renderCutList(song) {
  const box = $(song === "A" ? "cutListA" : "cutListB");
  if (!box) return;
  box.innerHTML = "";
  const cuts = cutsFor(song);
  if (!cuts.length) {
    const empty = document.createElement("div");
    empty.className = "cut-empty";
    empty.textContent = "No candidates yet";
    box.appendChild(empty);
    return;
  }
  for (const cut of cuts) {
    const active = cut.id === state.selectedCutIds[song];
    const row = document.createElement("div");
    row.className = `cut-row ${active ? "is-active" : ""}`;
    const score = Number.isFinite(Number(cut.score)) ? Number(cut.score).toFixed(2) : "--";
    row.innerHTML = `<span>${fmt(cut.time)}</span><input class="cut-label-input" value="${escapeAttr(cut.label || "")}" aria-label="${song} candidate description" /><span>${score}</span>`;
    row.onclick = () => {
      setActivePointFromCut(song, cut.id);
      saveSelection();
      seekAudio(song, cut.time);
    };
    const input = row.querySelector("input");
    input.addEventListener("click", (ev) => ev.stopPropagation());
    input.addEventListener("change", () => {
      cut.label = normalizeLabel(input.value);
      input.value = cut.label;
      cut.manual = true;
      saveCutCandidates(song);
      renderAll();
    });
    input.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        input.blur();
      }
    });
    box.appendChild(row);
  }
}

function versionedAssetUrl(url, payload) {
  if (!url) return "";
  if (/[?&]v=/.test(url)) return url;
  const token = payload?.asset_version || payload?.generated_at || Date.now();
  return `${url}${url.includes("?") ? "&" : "?"}v=${encodeURIComponent(token)}`;
}

function setAudioSource(id, url) {
  const audio = $(id);
  if (audio.src !== url) {
    audio.src = url;
    audio.load();
  }
}

function renderGenerated(payload) {
  const transition = versionedAssetUrl(payload?.transition_mp3_url || payload?.transition_wav_url || "", payload);
  const full = versionedAssetUrl(payload?.full_mp3_url || payload?.full_wav_url || "", payload);
  setAudioSource("transitionAudio", transition);
  $("transitionDownload").href = transition || "#";
  $("transitionDownload").download = "transition_mix.mp3";
  setAudioSource("fullSongAudio", full);
  $("fullSongDownload").href = full || "#";
  $("fullSongDownload").download = "full_song.mp3";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function escapeAttr(value) {
  return escapeHtml(value).replaceAll("`", "&#096;");
}

function renderStems() {
  const box = $("stemsList");
  box.innerHTML = "";
  for (const song of ["A", "B"]) {
    for (const [name, url] of Object.entries(state.songs[song]?.stems || {})) {
      const a = document.createElement("a");
      a.href = url;
      a.textContent = `${song} ${name}`;
      a.download = `${song}_${name}.wav`;
      box.appendChild(a);
    }
  }
}

updateSnapReadout();
