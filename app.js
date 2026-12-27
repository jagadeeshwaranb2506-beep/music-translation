const state = {
  tracks: [],
  activeTrack: null,
  activeJobId: null,
  pollTimer: null,
  statusTimer: null,
  mp3Available: false,
};

const els = {
  cpuBadge: document.getElementById("cpu-badge"),
  mp3Badge: document.getElementById("mp3-badge"),
  modelBadge: document.getElementById("model-badge"),
  preloadBtn: document.getElementById("preload-btn"),
  form: document.getElementById("generate-form"),
  promptInput: document.getElementById("prompt-input"),
  charCount: document.getElementById("char-count"),
  presetsContainer: document.getElementById("presets-container"),
  durationSlider: document.getElementById("duration-slider"),
  durationValue: document.getElementById("duration-value"),
  guidanceSlider: document.getElementById("guidance-slider"),
  guidanceValue: document.getElementById("guidance-value"),
  temperatureSlider: document.getElementById("temperature-slider"),
  temperatureValue: document.getElementById("temperature-value"),
  seedInput: document.getElementById("seed-input"),
  mp3Checkbox: document.getElementById("mp3-checkbox"),
  generateBtn: document.getElementById("generate-btn"),
  jobBanner: document.getElementById("job-banner"),
  jobStage: document.getElementById("job-stage"),
  jobTimer: document.getElementById("job-timer"),
  errorBanner: document.getElementById("error-banner"),
  activeEnginePill: document.getElementById("active-engine-pill"),
  playerEmpty: document.getElementById("player-empty"),
  playerActive: document.getElementById("player-active"),
  playerTitle: document.getElementById("player-title"),
  playerPrompt: document.getElementById("player-prompt"),
  waveformCanvas: document.getElementById("waveform-canvas"),
  audioPlayer: document.getElementById("audio-player"),
  playerStats: document.getElementById("player-stats"),
  downloadWav: document.getElementById("download-wav"),
  downloadMp3: document.getElementById("download-mp3"),
  libraryCount: document.getElementById("library-count"),
  libraryList: document.getElementById("library-list"),
};

function showError(message) {
  els.errorBanner.textContent = message;
  els.errorBanner.classList.remove("hidden");
}

function clearError() {
  els.errorBanner.textContent = "";
  els.errorBanner.classList.add("hidden");
}

function updateCharCount() {
  els.charCount.textContent = `${els.promptInput.value.length} / 500`;
}

async function fetchJSON(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }
  return data;
}

async function refreshStatus() {
  try {
    const data = await fetchJSON("/api/status");
    const mg = data.musicgen || {};

    els.cpuBadge.textContent = `Local CPU · ${mg.torch_threads || 4} Threads`;
    state.mp3Available = Boolean(data.mp3_available);

    if (state.mp3Available) {
      els.mp3Badge.textContent = "WAV + MP3 Ready";
      els.mp3Badge.className = "pill pill-ok";
    } else {
      els.mp3Badge.textContent = "WAV Only (No MP3 encoder)";
      els.mp3Badge.className = "pill pill-warn";
      els.mp3Checkbox.checked = false;
      els.mp3Checkbox.disabled = true;
    }

    if (!mg.dependencies_installed) {
      els.modelBadge.textContent = "MusicGen: Torch/Transformers Missing";
      els.modelBadge.className = "pill pill-err";
      els.preloadBtn.disabled = true;
    } else if (mg.status === "ready") {
      els.modelBadge.textContent = mg.quantized_int8
        ? "MusicGen Ready (Int8 CPU)"
        : "MusicGen Ready (CPU)";
      els.modelBadge.className = "pill pill-ok";
      els.preloadBtn.textContent = "Model Ready";
      els.preloadBtn.disabled = true;
    } else if (mg.status === "loading") {
      els.modelBadge.textContent = "MusicGen Loading...";
      els.modelBadge.className = "pill pill-warn";
      els.preloadBtn.disabled = true;
    } else if (mg.status === "error") {
      els.modelBadge.textContent = "MusicGen Error";
      els.modelBadge.className = "pill pill-err";
      els.preloadBtn.disabled = false;
      els.preloadBtn.textContent = "Retry Load";
    } else {
      els.modelBadge.textContent = mg.cached_locally
        ? "MusicGen Cached (Not Loaded)"
        : "MusicGen: Lazy Download";
      els.modelBadge.className = "pill pill-warn";
      els.preloadBtn.disabled = false;
      els.preloadBtn.textContent = mg.cached_locally ? "Load Model" : "Download & Load";
    }
  } catch (err) {
    els.modelBadge.textContent = "Server Offline";
    els.modelBadge.className = "pill pill-err";
  }
}

async function loadPresets() {
  try {
    const data = await fetchJSON("/api/presets");
    els.presetsContainer.replaceChildren();
    (data.presets || []).forEach((preset) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.textContent = preset.label;
      btn.title = preset.prompt;
      btn.addEventListener("click", () => {
        els.promptInput.value = preset.prompt;
        if (preset.duration) {
          els.durationSlider.value = String(preset.duration);
          els.durationValue.textContent = `${preset.duration}s`;
        }
        updateCharCount();
      });
      els.presetsContainer.appendChild(btn);
    });
  } catch {
    // Non-fatal if presets fail to load.
  }
}

function drawWaveform(track, progressRatio = 0) {
  const canvas = els.waveformCanvas;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const peaks = track?.waveform_peaks?.length
    ? track.waveform_peaks
    : new Array(72).fill(0.2);

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const barGap = 2;
  const barWidth = Math.max(2, (w - barGap * (peaks.length - 1)) / peaks.length);
  const centerY = h / 2;

  peaks.forEach((amp, idx) => {
    const x = idx * (barWidth + barGap);
    const barHeight = Math.max(6, amp * (h - 16));
    const ratio = idx / peaks.length;
    ctx.fillStyle = ratio <= progressRatio ? "#06b6d4" : "#4f46e5";
    ctx.beginPath();
    ctx.roundRect(x, centerY - barHeight / 2, barWidth, barHeight, 3);
    ctx.fill();
  });
}

function selectTrack(track, autoPlay = false) {
  state.activeTrack = track;
  els.playerEmpty.classList.add("hidden");
  els.playerActive.classList.remove("hidden");

  els.playerTitle.textContent = track.title;
  els.playerPrompt.textContent = track.prompt;
  els.activeEnginePill.textContent =
    track.engine === "musicgen" ? "MusicGen Small AI" : "Instant CPU Synth";
  els.activeEnginePill.className =
    track.engine === "musicgen" ? "pill pill-ok" : "pill pill-neutral";

  const audioFormat = track.mp3_filename ? "mp3" : "wav";
  els.audioPlayer.src = `/api/tracks/${track.id}/audio?format=${audioFormat}`;
  if (autoPlay) {
    els.audioPlayer.play().catch(() => {});
  }

  els.downloadWav.href = `/api/tracks/${track.id}/audio?format=wav&download=1`;
  if (track.mp3_filename) {
    els.downloadMp3.href = `/api/tracks/${track.id}/audio?format=mp3&download=1`;
    els.downloadMp3.classList.remove("hidden");
  } else {
    els.downloadMp3.classList.add("hidden");
  }

  els.playerStats.replaceChildren();
  const stats = [
    `Duration: ${track.actual_duration_seconds}s`,
    `Sample Rate: ${(track.sample_rate / 1000).toFixed(1)} kHz`,
    `Generated in ${track.generation_time_sec}s`,
  ];
  stats.forEach((label) => {
    const span = document.createElement("span");
    span.className = "pill";
    span.textContent = label;
    els.playerStats.appendChild(span);
  });

  drawWaveform(track, 0);
}

function renderLibrary() {
  els.libraryCount.textContent = `${state.tracks.length} track${
    state.tracks.length === 1 ? "" : "s"
  }`;
  els.libraryList.replaceChildren();

  if (state.tracks.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No generated tracks yet. Your creations will appear here.";
    els.libraryList.appendChild(empty);
    return;
  }

  state.tracks.forEach((track) => {
    const row = document.createElement("div");
    row.className = "track-item";

    const info = document.createElement("div");
    info.className = "track-info";

    const title = document.createElement("div");
    title.className = "track-item-title";
    title.textContent = track.title;

    const meta = document.createElement("div");
    meta.className = "track-item-meta";
    const engineName = track.engine === "musicgen" ? "MusicGen AI" : "CPU Synth";
    meta.textContent = `${engineName} · ${track.actual_duration_seconds}s · Built in ${track.generation_time_sec}s`;

    info.appendChild(title);
    info.appendChild(meta);

    const actions = document.createElement("div");
    actions.className = "track-actions";

    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = "btn btn-secondary btn-sm";
    playBtn.textContent = "Play";
    playBtn.addEventListener("click", () => selectTrack(track, true));
    actions.appendChild(playBtn);

    const reuseBtn = document.createElement("button");
    reuseBtn.type = "button";
    reuseBtn.className = "btn btn-secondary btn-sm";
    reuseBtn.textContent = "Reuse Prompt";
    reuseBtn.addEventListener("click", () => {
      els.promptInput.value = track.prompt;
      updateCharCount();
      els.promptInput.focus();
    });
    actions.appendChild(reuseBtn);

    const wavLink = document.createElement("a");
    wavLink.className = "btn btn-secondary btn-sm";
    wavLink.href = `/api/tracks/${track.id}/audio?format=wav&download=1`;
    wavLink.textContent = "WAV";
    actions.appendChild(wavLink);

    if (track.mp3_filename) {
      const mp3Link = document.createElement("a");
      mp3Link.className = "btn btn-secondary btn-sm";
      mp3Link.href = `/api/tracks/${track.id}/audio?format=mp3&download=1`;
      mp3Link.textContent = "MP3";
      actions.appendChild(mp3Link);
    }

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn btn-danger btn-sm";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", async () => {
      await fetchJSON(`/api/tracks/${track.id}`, { method: "DELETE" });
      if (state.activeTrack && state.activeTrack.id === track.id) {
        state.activeTrack = null;
        els.audioPlayer.pause();
        els.playerActive.classList.add("hidden");
        els.playerEmpty.classList.remove("hidden");
      }
      await loadTracks();
    });
    actions.appendChild(delBtn);

    row.appendChild(info);
    row.appendChild(actions);
    els.libraryList.appendChild(row);
  });
}

async function loadTracks(selectLatest = false) {
  try {
    const data = await fetchJSON("/api/tracks");
    state.tracks = data.tracks || [];
    renderLibrary();
    if (selectLatest && state.tracks.length > 0) {
      selectTrack(state.tracks[0], true);
    } else if (!state.activeTrack && state.tracks.length > 0) {
      selectTrack(state.tracks[0], false);
    }
  } catch (err) {
    showError(err.message);
  }
}

function stopPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

async function pollJob(jobId) {
  try {
    const job = await fetchJSON(`/api/jobs/${jobId}`);
    els.jobStage.textContent = job.stage || "Working...";
    els.jobTimer.textContent = `Elapsed: ${job.elapsed_seconds}s`;

    if (job.status === "completed") {
      stopPolling();
      els.jobBanner.classList.add("hidden");
      els.generateBtn.disabled = false;
      els.generateBtn.textContent = "Generate Music";
      await refreshStatus();
      await loadTracks(true);
    } else if (job.status === "failed") {
      stopPolling();
      els.jobBanner.classList.add("hidden");
      els.generateBtn.disabled = false;
      els.generateBtn.textContent = "Generate Music";
      showError(job.error || "Music generation failed.");
      await refreshStatus();
    }
  } catch (err) {
    stopPolling();
    els.jobBanner.classList.add("hidden");
    els.generateBtn.disabled = false;
    els.generateBtn.textContent = "Generate Music";
    showError(err.message);
  }
}

els.promptInput.addEventListener("input", updateCharCount);
els.durationSlider.addEventListener("input", () => {
  els.durationValue.textContent = `${els.durationSlider.value}s`;
});
els.guidanceSlider.addEventListener("input", () => {
  els.guidanceValue.textContent = Number(els.guidanceSlider.value).toFixed(1);
});
els.temperatureSlider.addEventListener("input", () => {
  els.temperatureValue.textContent = Number(els.temperatureSlider.value).toFixed(1);
});

els.preloadBtn.addEventListener("click", async () => {
  clearError();
  try {
    await fetchJSON("/api/models/load", { method: "POST" });
    await refreshStatus();
  } catch (err) {
    showError(err.message);
  }
});

els.audioPlayer.addEventListener("timeupdate", () => {
  if (!state.activeTrack || !els.audioPlayer.duration) return;
  const ratio = els.audioPlayer.currentTime / els.audioPlayer.duration;
  drawWaveform(state.activeTrack, ratio);
});

els.waveformCanvas.addEventListener("click", (event) => {
  if (!state.activeTrack || !els.audioPlayer.duration) return;
  const rect = els.waveformCanvas.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
  els.audioPlayer.currentTime = ratio * els.audioPlayer.duration;
  drawWaveform(state.activeTrack, ratio);
});

els.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearError();

  const prompt = els.promptInput.value.trim();
  if (prompt.length < 3) {
    showError("Please enter a prompt with at least 3 characters.");
    return;
  }

  const engine =
    document.querySelector('input[name="engine"]:checked')?.value || "musicgen";
  const seedRaw = els.seedInput.value.trim();

  const payload = {
    prompt,
    engine,
    duration_seconds: Number(els.durationSlider.value),
    guidance_scale: Number(els.guidanceSlider.value),
    temperature: Number(els.temperatureSlider.value),
    seed: seedRaw === "" ? null : Number(seedRaw),
    export_mp3: els.mp3Checkbox.checked,
  };

  els.generateBtn.disabled = true;
  els.generateBtn.textContent = "Generating...";
  els.jobBanner.classList.remove("hidden");
  els.jobStage.textContent = "Submitting generation job...";
  els.jobTimer.textContent = "Elapsed: 0.0s";

  try {
    const job = await fetchJSON("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.activeJobId = job.id;
    stopPolling();
    state.pollTimer = setInterval(() => pollJob(job.id), 900);
    await pollJob(job.id);
  } catch (err) {
    els.jobBanner.classList.add("hidden");
    els.generateBtn.disabled = false;
    els.generateBtn.textContent = "Generate Music";
    showError(err.message);
  }
});

(async function init() {
  updateCharCount();
  await Promise.all([refreshStatus(), loadPresets(), loadTracks(false)]);
  state.statusTimer = setInterval(refreshStatus, 5000);
})();
