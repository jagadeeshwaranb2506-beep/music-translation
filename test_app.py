"""Automated tests for audio export, storage, synthesis, and FastAPI endpoints."""

from __future__ import annotations

import time
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.audio_utils import can_encode_mp3, compute_waveform_peaks, export_audio, normalize_audio
from app.config import Settings
from app.main import create_app
from app.music_engine import GenerationOutput, GenerationRequest, ProceduralSynthEngine
from app.storage import TrackStore


def _make_test_settings(tmp_path: Path) -> Settings:
    project_root = Path(__file__).resolve().parent.parent
    return Settings(
        base_dir=project_root,
        static_dir=project_root / "static",
        output_dir=tmp_path / "outputs",
        hf_home=str(tmp_path / "hf_cache"),
    )


def test_audio_normalization_and_export(tmp_path: Path) -> None:
    sr = 32000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sine = 2.5 * np.sin(2.0 * np.pi * 440.0 * t)  # Intentionally hot signal

    normalized = normalize_audio(sine)
    assert float(np.max(np.abs(normalized))) <= 0.93

    peaks = compute_waveform_peaks(normalized, num_bins=32)
    assert len(peaks) == 32
    assert max(peaks) == 1.0

    exported = export_audio(
        samples=sine,
        sample_rate=sr,
        output_dir=tmp_path,
        file_stem="unit_test",
        export_mp3=True,
    )
    assert exported.wav_path.is_file()
    with wave.open(str(exported.wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == sr
        assert wf.getnframes() == sr

    if can_encode_mp3():
        assert exported.mp3_path is not None and exported.mp3_path.is_file()
        assert exported.mp3_path.stat().st_size > 1000


def test_track_store_crud_and_cleanup(tmp_path: Path) -> None:
    store = TrackStore(tmp_path)
    wav_file = tmp_path / "track_abc.wav"
    wav_file.write_bytes(b"RIFFtest")

    record = {
        "id": "abc",
        "title": "Test Track",
        "wav_filename": "track_abc.wav",
        "mp3_filename": None,
    }
    store.add_track(record)
    assert len(store.list_tracks()) == 1
    assert store.resolve_audio_path("abc", "wav") == wav_file.resolve()
    assert store.resolve_audio_path("abc", "mp3") is None

    assert store.delete_track("abc") is True
    assert not wav_file.exists()
    assert store.list_tracks() == []


def test_procedural_synth_reproducible() -> None:
    engine = ProceduralSynthEngine()
    req = GenerationRequest(
        prompt="Dreamy lo-fi chill beat at 85 bpm",
        engine="synth",
        duration_seconds=2.5,
        seed=42,
    )
    out1 = engine.generate(req)
    out2 = engine.generate(req)
    assert out1.sample_rate == 32000
    assert out1.samples.size == int(2.5 * 32000)
    assert np.allclose(out1.samples, out2.samples)


def _poll_job_until_done(client: TestClient, job_id: str, timeout_sec: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        job = res.json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for generation job")


def test_api_synth_generation_and_downloads(tmp_path: Path) -> None:
    app = create_app(_make_test_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/index.html").status_code == 200
        assert client.get("/api/health").json() == {"status": "ok"}

        status_res = client.get("/api/status")
        assert status_res.status_code == 200
        assert "musicgen" in status_res.json()

        presets_res = client.get("/api/presets")
        assert len(presets_res.json()["presets"]) >= 4

        gen_res = client.post(
            "/api/generate",
            json={
                "prompt": "Upbeat synthwave melody 110 bpm",
                "engine": "synth",
                "duration_seconds": 2.0,
                "seed": 7,
                "export_mp3": True,
            },
        )
        assert gen_res.status_code == 202
        job = _poll_job_until_done(client, gen_res.json()["id"])
        assert job["status"] == "completed"
        track = job["track"]
        track_id = track["id"]

        wav_res = client.get(f"/api/tracks/{track_id}/audio?format=wav&download=1")
        assert wav_res.status_code == 200
        assert wav_res.headers["content-type"].startswith("audio/wav")
        assert wav_res.content[:4] == b"RIFF"

        if track["mp3_filename"]:
            mp3_res = client.get(f"/api/tracks/{track_id}/audio?format=mp3")
            assert mp3_res.status_code == 200
            assert mp3_res.headers["content-type"].startswith("audio/mpeg")

        del_res = client.delete(f"/api/tracks/{track_id}")
        assert del_res.status_code == 200
        assert client.get(f"/api/tracks/{track_id}").status_code == 404


def test_api_musicgen_mocked_flow(tmp_path: Path) -> None:
    app = create_app(_make_test_settings(tmp_path))
    fake_audio = np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 2.0, 64000, dtype=np.float32))
    mock_output = GenerationOutput(
        samples=fake_audio,
        sample_rate=32000,
        engine="musicgen",
        model_id="facebook/musicgen-small",
        generation_time_sec=0.12,
    )

    with TestClient(app) as client:
        with patch.object(app.state.manager.musicgen, "generate", return_value=mock_output):
            res = client.post(
                "/api/generate",
                json={
                    "prompt": "Warm cinematic piano and strings",
                    "engine": "musicgen",
                    "duration_seconds": 2.0,
                    "export_mp3": False,
                },
            )
            assert res.status_code == 202
            job = _poll_job_until_done(client, res.json()["id"])
            assert job["status"] == "completed"
            assert job["track"]["engine"] == "musicgen"
            assert job["track"]["actual_duration_seconds"] == 2.0
