"""Local CPU AI music generation (MusicGen) and instant procedural synth engines."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from app.audio_utils import can_encode_mp3, export_audio
from app.config import Settings
from app.storage import TrackStore


@dataclass(frozen=True)
class GenerationRequest:
    """Validated parameters for a single music generation job."""

    prompt: str
    engine: str = "musicgen"
    duration_seconds: float = 6.0
    guidance_scale: float = 3.0
    temperature: float = 1.0
    seed: Optional[int] = None
    export_mp3: bool = True


@dataclass(frozen=True)
class GenerationOutput:
    """Raw audio samples produced by an engine before disk export."""

    samples: np.ndarray
    sample_rate: int
    engine: str
    model_id: str
    generation_time_sec: float


def _sanitize_title(prompt: str) -> str:
    cleaned = re.sub(r"\s+", " ", prompt).strip()
    if len(cleaned) <= 52:
        return cleaned or "Untitled Track"
    return cleaned[:49].rstrip() + "..."


class MusicGenEngine:
    """Local CPU wrapper around Hugging Face `facebook/musicgen-small`."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_id = settings.model_id
        self.status = "unloaded"  # unloaded | loading | ready | error
        self.error_message: Optional[str] = None
        self.quantized_active = False
        self._processor: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._gen_lock = threading.Lock()

    def is_dependencies_installed(self) -> bool:
        """Check whether torch and transformers are importable."""
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )

    def is_cached_locally(self) -> bool:
        """Best-effort check for whether model weights exist in HF_HOME cache."""
        hub_dir = Path(self.settings.hf_home) / "hub"
        repo_folder = f"models--{self.model_id.replace('/', '--')}"
        snapshots = hub_dir / repo_folder / "snapshots"
        return snapshots.is_dir() and any(snapshots.iterdir())

    def get_status(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "status": self.status,
            "dependencies_installed": self.is_dependencies_installed(),
            "cached_locally": self.is_cached_locally(),
            "quantized_int8": self.quantized_active,
            "torch_threads": self.settings.torch_threads,
            "error": self.error_message,
        }

    def load_model(self, status_cb: Optional[Callable[[str], None]] = None) -> None:
        """Load MusicGen processor and weights onto CPU (thread-safe, idempotent)."""
        if self.status == "ready" and self._model is not None:
            return

        with self._load_lock:
            if self.status == "ready" and self._model is not None:
                return

            self.status = "loading"
            self.error_message = None
            if status_cb:
                status_cb("Loading MusicGen model weights onto CPU...")

            try:
                import torch
                from transformers import AutoProcessor, MusicgenForConditionalGeneration

                torch.set_num_threads(self.settings.torch_threads)
                processor = AutoProcessor.from_pretrained(self.model_id)

                kwargs: dict[str, Any] = {"torch_dtype": torch.float32}
                if importlib.util.find_spec("accelerate") is not None:
                    kwargs["low_cpu_mem_usage"] = True

                model = MusicgenForConditionalGeneration.from_pretrained(
                    self.model_id, **kwargs
                )
                model.to("cpu")
                model.eval()

                quantized = False
                if self.settings.low_ram_int8:
                    try:
                        model = torch.ao.quantization.quantize_dynamic(
                            model, {torch.nn.Linear}, dtype=torch.qint8
                        )
                        quantized = True
                    except Exception:
                        # Keep fp32 model if dynamic int8 quantization isn't supported.
                        quantized = False

                self._processor = processor
                self._model = model
                self.quantized_active = quantized
                self.status = "ready"
            except Exception as exc:
                self.status = "error"
                self.error_message = str(exc)
                raise

    def generate(
        self,
        req: GenerationRequest,
        stage_cb: Optional[Callable[[str], None]] = None,
    ) -> GenerationOutput:
        """Generate raw mono waveform samples from a text prompt using MusicGen on CPU."""
        if self.status != "ready" or self._model is None:
            self.load_model(status_cb=stage_cb)

        import torch

        with self._gen_lock:
            if stage_cb:
                stage_cb(
                    f"Generating {req.duration_seconds:.0f}s of AI audio on CPU..."
                )

            t0 = time.perf_counter()
            if req.seed is not None:
                torch.manual_seed(int(req.seed))

            inputs = self._processor(
                text=[req.prompt],
                padding=True,
                return_tensors="pt",
            )

            audio_cfg = getattr(self._model.config, "audio_encoder", None)
            sample_rate = int(getattr(audio_cfg, "sampling_rate", 32000))
            frame_rate = float(getattr(audio_cfg, "frame_rate", 50.0))
            max_new_tokens = max(
                50, min(1500, int(round(req.duration_seconds * frame_rate)))
            )

            with torch.inference_mode():
                audio_values = self._model.generate(
                    **inputs,
                    do_sample=True,
                    guidance_scale=float(req.guidance_scale),
                    temperature=float(req.temperature),
                    max_new_tokens=max_new_tokens,
                )

            elapsed = round(time.perf_counter() - t0, 2)
            samples = audio_values[0].detach().cpu().numpy()
            return GenerationOutput(
                samples=samples,
                sample_rate=sample_rate,
                engine="musicgen",
                model_id=self.model_id,
                generation_time_sec=elapsed,
            )


class ProceduralSynthEngine:
    """Fast zero-download polyphonic DSP synthesizer guided by prompt keywords."""

    SAMPLE_RATE = 32000

    # Minor pentatonic & major chord progressions in semitone offsets from root MIDI.
    _PROGRESSIONS = {
        "melancholic": ([0, -4, -2, -5], [0, 3, 7, 10]),
        "uplifting": ([0, 7, 9, 5], [0, 4, 7, 11]),
        "cinematic": ([0, -4, -2, -5], [0, 7, 12, 15]),
        "electronic": ([0, 0, 3, 5], [0, 7, 12, 19]),
        "chill": ([0, 5, -2, 3], [0, 4, 7, 11]),
    }

    @staticmethod
    def _midi_to_hz(midi_note: float) -> float:
        return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))

    @staticmethod
    def _infer_style(prompt: str, seed: Optional[int]) -> dict[str, Any]:
        text = prompt.lower()
        digest = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16)
        rng_seed = seed if seed is not None else digest

        bpm_match = re.search(r"\b(\d{2,3})\s*bpm\b", text)
        if bpm_match:
            bpm = max(60, min(160, int(bpm_match.group(1))))
        elif any(k in text for k in ("ambient", "drone", "sleep", "meditation")):
            bpm = 72
        elif any(k in text for k in ("lofi", "lo-fi", "chill", "jazz", "rain")):
            bpm = 84
        elif any(k in text for k in ("house", "techno", "edm", "dance", "upbeat")):
            bpm = 124
        elif any(k in text for k in ("synthwave", "rock", "cyberpunk", "energetic")):
            bpm = 112
        else:
            bpm = 96

        if any(k in text for k in ("sad", "dark", "rain", "melanchol", "minor")):
            mood = "melancholic"
            root_midi = 57  # A3
        elif any(k in text for k in ("epic", "cinematic", "orchestra", "film")):
            mood = "cinematic"
            root_midi = 50  # D3
        elif any(k in text for k in ("happy", "bright", "sunny", "pop", "uplift")):
            mood = "uplifting"
            root_midi = 60  # C4
        elif any(k in text for k in ("house", "techno", "synthwave", "cyber", "8-bit")):
            mood = "electronic"
            root_midi = 53  # F3
        else:
            mood = "chill"
            root_midi = 55  # G3

        has_drums = not any(
            k in text for k in ("ambient", "solo piano", "no drums", "acoustic")
        )
        bright = any(
            k in text for k in ("synth", "8-bit", "chiptune", "rock", "edm", "bright")
        )
        return {
            "bpm": bpm,
            "mood": mood,
            "root_midi": root_midi,
            "has_drums": has_drums,
            "bright": bright,
            "rng_seed": rng_seed,
        }

    def generate(
        self,
        req: GenerationRequest,
        stage_cb: Optional[Callable[[str], None]] = None,
    ) -> GenerationOutput:
        if stage_cb:
            stage_cb("Synthesizing polyphonic audio from prompt...")

        t0 = time.perf_counter()
        style = self._infer_style(req.prompt, req.seed)
        rng = np.random.default_rng(style["rng_seed"])

        sr = self.SAMPLE_RATE
        duration = float(req.duration_seconds)
        total_samples = max(sr, int(round(duration * sr)))
        mix = np.zeros(total_samples, dtype=np.float32)

        beat_sec = 60.0 / float(style["bpm"])
        bar_sec = beat_sec * 4.0
        roots, chord_shape = self._PROGRESSIONS[style["mood"]]
        root_midi = style["root_midi"]

        # 1. Warm chord pad + bassline per bar.
        num_bars = max(1, int(math.ceil(duration / bar_sec)))
        for bar_idx in range(num_bars):
            start_s = bar_idx * bar_sec
            end_s = min(duration, (bar_idx + 1) * bar_sec)
            start_idx = int(start_s * sr)
            end_idx = min(total_samples, int(end_s * sr))
            seg_len = end_idx - start_idx
            if seg_len <= 0:
                continue

            t = np.arange(seg_len, dtype=np.float32) / float(sr)
            env = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (seg_len / sr - t) / 0.12)
            env = np.clip(env, 0.0, 1.0)

            chord_root = root_midi + roots[bar_idx % len(roots)]
            # Bass octave below.
            bass_freq = self._midi_to_hz(chord_root - 12)
            bass_wave = np.sin(2.0 * np.pi * bass_freq * t) + 0.25 * np.sin(
                4.0 * np.pi * bass_freq * t
            )
            mix[start_idx:end_idx] += 0.26 * env * bass_wave

            for interval in chord_shape:
                freq = self._midi_to_hz(chord_root + interval)
                detune = 1.003
                pad = 0.5 * (
                    np.sin(2.0 * np.pi * freq * t)
                    + np.sin(2.0 * np.pi * (freq * detune) * t)
                )
                if style["bright"]:
                    pad += 0.25 * np.sin(4.0 * np.pi * freq * t)
                mix[start_idx:end_idx] += 0.11 * env * pad

        # 2. Melodic arpeggio / lead notes on eighth-note grid.
        step_sec = beat_sec / 2.0
        num_steps = max(1, int(duration / step_sec))
        scale = [0, 2, 3, 5, 7, 10, 12, 14]
        for step_idx in range(num_steps):
            if rng.random() < 0.28:
                continue
            note_start = int(step_idx * step_sec * sr)
            note_len = min(int(step_sec * 1.4 * sr), total_samples - note_start)
            if note_len <= 16:
                continue

            bar_idx = int((step_idx * step_sec) / bar_sec)
            chord_root = root_midi + roots[bar_idx % len(roots)]
            melody_midi = chord_root + 12 + int(rng.choice(scale))
            freq = self._midi_to_hz(melody_midi)
            t = np.arange(note_len, dtype=np.float32) / float(sr)
            pluck_env = np.minimum(1.0, t / 0.01) * np.exp(-5.2 * t)
            tone = np.sin(2.0 * np.pi * freq * t) + 0.3 * np.sin(
                4.0 * np.pi * freq * t
            )
            mix[note_start : note_start + note_len] += 0.18 * pluck_env * tone

        # 3. Subtle kick and hi-hat groove if rhythm matches prompt.
        if style["has_drums"]:
            num_beats = max(1, int(duration / beat_sec))
            for beat_idx in range(num_beats):
                b_start = int(beat_idx * beat_sec * sr)
                if beat_idx % 2 == 0:
                    k_len = min(int(0.18 * sr), total_samples - b_start)
                    if k_len > 8:
                        tk = np.arange(k_len, dtype=np.float32) / float(sr)
                        freq_sweep = 120.0 * np.exp(-18.0 * tk) + 46.0
                        kick = np.sin(2.0 * np.pi * freq_sweep * tk) * np.exp(-12.0 * tk)
                        mix[b_start : b_start + k_len] += 0.32 * kick
                else:
                    s_len = min(int(0.11 * sr), total_samples - b_start)
                    if s_len > 8:
                        ts = np.arange(s_len, dtype=np.float32) / float(sr)
                        noise = rng.normal(0.0, 1.0, size=s_len).astype(np.float32)
                        snare = noise * np.exp(-26.0 * ts)
                        mix[b_start : b_start + s_len] += 0.14 * snare

                # Off-beat hi-hat
                hh_start = int((beat_idx + 0.5) * beat_sec * sr)
                hh_len = min(int(0.05 * sr), total_samples - hh_start)
                if hh_start < total_samples and hh_len > 8:
                    th = np.arange(hh_len, dtype=np.float32) / float(sr)
                    hat = rng.normal(0.0, 1.0, size=hh_len).astype(np.float32) * np.exp(
                        -65.0 * th
                    )
                    mix[hh_start : hh_start + hh_len] += 0.06 * hat

        # Smooth fade-in and fade-out at track edges.
        fade_len = min(int(0.08 * sr), total_samples // 4)
        if fade_len > 1:
            mix[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            mix[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

        elapsed = round(time.perf_counter() - t0, 3)
        return GenerationOutput(
            samples=mix,
            sample_rate=sr,
            engine="synth",
            model_id="procedural-synth-v1",
            generation_time_sec=elapsed,
        )


@dataclass
class JobState:
    """Mutable state of a background generation job."""

    id: str
    prompt: str
    engine: str
    status: str = "queued"  # queued | loading_model | generating | encoding | completed | failed
    stage: str = "Queued for processing..."
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    track: Optional[dict[str, Any]] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        end_ref = self.finished_at if self.finished_at is not None else time.time()
        start_ref = self.started_at if self.started_at is not None else self.created_at
        return {
            "id": self.id,
            "prompt": self.prompt,
            "engine": self.engine,
            "status": self.status,
            "stage": self.stage,
            "elapsed_seconds": round(max(0.0, end_ref - start_ref), 1),
            "track": self.track,
            "error": self.error,
        }


class MusicGenerationManager:
    """Coordinates async generation jobs, model preloading, and track storage."""

    def __init__(self, settings: Settings, store: TrackStore) -> None:
        self.settings = settings
        self.store = store
        self.musicgen = MusicGenEngine(settings)
        self.synth = ProceduralSynthEngine()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="music-gen")
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}

    def get_system_status(self) -> dict[str, Any]:
        return {
            "device": "cpu",
            "mp3_available": can_encode_mp3(),
            "hf_home": self.settings.hf_home,
            "limits": {
                "min_duration_seconds": self.settings.min_duration_sec,
                "max_duration_seconds": self.settings.max_duration_sec,
                "default_duration_seconds": self.settings.default_duration_sec,
            },
            "musicgen": self.musicgen.get_status(),
        }

    def trigger_model_preload(self) -> dict[str, Any]:
        if self.musicgen.status in ("loading", "ready"):
            return self.musicgen.get_status()
        self._executor.submit(self._preload_worker)
        return self.musicgen.get_status()

    def _preload_worker(self) -> None:
        try:
            self.musicgen.load_model()
        except Exception:
            # Error message is recorded on self.musicgen.error_message.
            pass

    def submit_job(self, req: GenerationRequest) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        job = JobState(id=job_id, prompt=req.prompt, engine=req.engine)
        with self._jobs_lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run_job, job_id, req)
        return job.to_dict()

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            for key, value in updates.items():
                setattr(job, key, value)

    def _run_job(self, job_id: str, req: GenerationRequest) -> None:
        self._update_job(job_id, started_at=time.time(), status="generating")
        try:
            if req.engine == "musicgen":
                if self.musicgen.status != "ready":
                    self._update_job(
                        job_id,
                        status="loading_model",
                        stage="Downloading/loading MusicGen Small onto CPU...",
                    )
                output = self.musicgen.generate(
                    req,
                    stage_cb=lambda msg: self._update_job(
                        job_id, status="generating", stage=msg
                    ),
                )
            elif req.engine == "synth":
                output = self.synth.generate(
                    req,
                    stage_cb=lambda msg: self._update_job(
                        job_id, status="generating", stage=msg
                    ),
                )
            else:
                raise ValueError(f"Unsupported engine '{req.engine}'.")

            self._update_job(
                job_id,
                status="encoding",
                stage="Encoding audio files (WAV/MP3)...",
            )
            track_id = uuid.uuid4().hex[:10]
            exported = export_audio(
                samples=output.samples,
                sample_rate=output.sample_rate,
                output_dir=self.settings.output_dir,
                file_stem=f"track_{track_id}",
                export_mp3=req.export_mp3,
            )

            record: dict[str, Any] = {
                "id": track_id,
                "title": _sanitize_title(req.prompt),
                "prompt": req.prompt,
                "engine": output.engine,
                "model_id": output.model_id,
                "requested_duration_seconds": req.duration_seconds,
                "actual_duration_seconds": exported.duration_seconds,
                "sample_rate": exported.sample_rate,
                "wav_filename": exported.wav_path.name,
                "mp3_filename": exported.mp3_path.name if exported.mp3_path else None,
                "waveform_peaks": exported.waveform_peaks,
                "generation_time_sec": output.generation_time_sec,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "params": {
                    "guidance_scale": req.guidance_scale,
                    "temperature": req.temperature,
                    "seed": req.seed,
                },
            }
            self.store.add_track(record)
            self._update_job(
                job_id,
                status="completed",
                stage="Ready to play and download.",
                finished_at=time.time(),
                track=record,
            )
        except Exception as exc:
            self._update_job(
                job_id,
                status="failed",
                stage="Generation failed.",
                finished_at=time.time(),
                error=str(exc),
            )
