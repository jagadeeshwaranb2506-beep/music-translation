"""Thread-safe JSON metadata store and safe file resolution for generated tracks."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Optional


class TrackStore:
    """Manages generated track metadata and audio files inside the output directory."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.output_dir / "tracks.json"
        self._lock = threading.Lock()
        if not self.index_path.exists():
            self._write_all([])

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.index_path.exists():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def _write_all(self, tracks: list[dict[str, Any]]) -> None:
        tmp_path = self.index_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(tracks, indent=2), encoding="utf-8")
        tmp_path.replace(self.index_path)

    def list_tracks(self) -> list[dict[str, Any]]:
        """Return all stored tracks newest-first."""
        with self._lock:
            return list(self._read_all())

    def get_track(self, track_id: str) -> Optional[dict[str, Any]]:
        """Fetch a single track metadata entry by ID."""
        with self._lock:
            for item in self._read_all():
                if item.get("id") == track_id:
                    return item
        return None

    def add_track(self, record: dict[str, Any]) -> dict[str, Any]:
        """Insert a newly generated track at the top of the library."""
        with self._lock:
            tracks = self._read_all()
            tracks.insert(0, record)
            self._write_all(tracks)
        return record

    def delete_track(self, track_id: str) -> bool:
        """Delete a track's metadata and associated WAV/MP3 files."""
        with self._lock:
            tracks = self._read_all()
            target: Optional[dict[str, Any]] = None
            remaining: list[dict[str, Any]] = []
            for item in tracks:
                if item.get("id") == track_id:
                    target = item
                else:
                    remaining.append(item)

            if target is None:
                return False

            for key in ("wav_filename", "mp3_filename"):
                filename = target.get(key)
                if filename:
                    candidate = (self.output_dir / str(filename)).resolve()
                    if candidate.parent == self.output_dir.resolve():
                        candidate.unlink(missing_ok=True)

            self._write_all(remaining)
            return True

    def resolve_audio_path(self, track_id: str, fmt: str) -> Optional[Path]:
        """Return a validated path inside output_dir for the requested audio format."""
        track = self.get_track(track_id)
        if not track:
            return None
        field = "wav_filename" if fmt == "wav" else "mp3_filename"
        filename = track.get(field)
        if not filename:
            return None
        candidate = (self.output_dir / str(filename)).resolve()
        if candidate.parent != self.output_dir.resolve() or not candidate.is_file():
            return None
        return candidate
