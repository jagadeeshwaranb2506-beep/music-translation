"""FastAPI web server and REST endpoints for the AI Music Generation Studio."""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import Settings, settings
from app.music_engine import GenerationRequest, MusicGenerationManager
from app.storage import TrackStore

PROMPT_PRESETS = [
    {
        "label": "Lo-Fi Chill Study",
        "genre": "Lo-Fi Hip Hop",
        "duration": 6,
        "prompt": "Warm lo-fi hip hop beat with dusty vinyl crackle, mellow Rhodes chords, and soft boom-bap drums",
    },
    {
        "label": "Cyberpunk Synthwave",
        "genre": "Synthwave",
        "duration": 6,
        "prompt": "1980s retro synthwave track with pulsing analog bassline, glowing arpeggios, and punchy gated snare",
    },
    {
        "label": "Cinematic Strings",
        "genre": "Orchestral",
        "duration": 8,
        "prompt": "Emotional cinematic orchestral strings with gentle piano motif and warm ambient reverb",
    },
    {
        "label": "Deep Ambient Space",
        "genre": "Ambient",
        "duration": 8,
        "prompt": "Dreamy deep space ambient synthesizer pad with slow shimmering harmonic textures and zero percussion",
    },
    {
        "label": "Acoustic Coffeehouse",
        "genre": "Acoustic Folk",
        "duration": 6,
        "prompt": "Gentle fingerpicked acoustic guitar melody with warm upright bass in an intimate cozy room",
    },
    {
        "label": "Upbeat Deep House",
        "genre": "Electronic",
        "duration": 6,
        "prompt": "Groovy upbeat deep house track at 124 bpm with funky bassline, crisp hi-hats, and lush synth stabs",
    },
]


class GenerateBody(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=500)
    engine: Literal["musicgen", "synth"] = "musicgen"
    duration_seconds: float = Field(
        default=settings.default_duration_sec,
        ge=settings.min_duration_sec,
        le=settings.max_duration_sec,
    )
    guidance_scale: float = Field(default=3.0, ge=1.0, le=10.0)
    temperature: float = Field(default=1.0, ge=0.2, le=2.0)
    seed: Optional[int] = Field(default=None, ge=0, le=2_147_483_647)
    export_mp3: bool = True


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    cfg = custom_settings or settings
    store = TrackStore(cfg.output_dir)
    manager = MusicGenerationManager(cfg, store)

    application = FastAPI(
        title="AI Music Generation Studio",
        description="Local CPU text-to-music web application with MusicGen & WAV/MP3 export.",
        version="1.0.0",
    )
    application.state.manager = manager
    application.state.store = store

    if cfg.static_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(cfg.static_dir)), name="static")

    @application.get("/", response_class=HTMLResponse)
    @application.get("/index.html", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        index_file = cfg.static_dir / "index.html"
        if not index_file.is_file():
            return HTMLResponse("<h1>AI Music Generation Studio</h1>", status_code=200)
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @application.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/api/status")
    def status() -> dict[str, object]:
        return manager.get_system_status()

    @application.get("/api/presets")
    def presets() -> dict[str, object]:
        return {"presets": PROMPT_PRESETS}

    @application.post("/api/models/load")
    def load_model() -> dict[str, object]:
        return manager.trigger_model_preload()

    @application.post("/api/generate", status_code=202)
    def generate_music(body: GenerateBody) -> dict[str, object]:
        req = GenerationRequest(
            prompt=body.prompt.strip(),
            engine=body.engine,
            duration_seconds=body.duration_seconds,
            guidance_scale=body.guidance_scale,
            temperature=body.temperature,
            seed=body.seed,
            export_mp3=body.export_mp3,
        )
        return manager.submit_job(req)

    @application.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, object]:
        job = manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @application.get("/api/tracks")
    def list_tracks() -> dict[str, object]:
        return {"tracks": store.list_tracks()}

    @application.get("/api/tracks/{track_id}")
    def get_track(track_id: str) -> dict[str, object]:
        track = store.get_track(track_id)
        if not track:
            raise HTTPException(status_code=404, detail="Track not found")
        return track

    @application.delete("/api/tracks/{track_id}")
    def delete_track(track_id: str) -> dict[str, bool]:
        deleted = store.delete_track(track_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Track not found")
        return {"deleted": True}

    @application.get("/api/tracks/{track_id}/audio")
    def get_track_audio(
        track_id: str,
        format: Literal["wav", "mp3"] = Query(default="wav"),
        download: bool = Query(default=False),
    ) -> FileResponse:
        audio_path = store.resolve_audio_path(track_id, format)
        if not audio_path:
            raise HTTPException(
                status_code=404,
                detail=f"Audio file in format '{format}' not found for track '{track_id}'.",
            )
        media_type = "audio/wav" if format == "wav" else "audio/mpeg"
        headers = {}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{audio_path.name}"'
        return FileResponse(path=str(audio_path), media_type=media_type, headers=headers)

    return application


app = create_app()
