"""Application configuration and environment defaults for local CPU music generation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file without extra dependencies."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


BASE_DIR = Path(__file__).resolve().parent.parent
_load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the AI Music Generator server and inference engines."""

    base_dir: Path = BASE_DIR
    static_dir: Path = BASE_DIR / "static"
    output_dir: Path = BASE_DIR / "outputs"
    model_id: str = os.getenv("MUSICGEN_MODEL_ID", "facebook/musicgen-small")
    hf_home: str = os.getenv("HF_HOME", str(BASE_DIR / ".hf_cache"))
    torch_threads: int = max(
        1, int(os.getenv("TORCH_THREADS", str(min(4, os.cpu_count() or 4))))
    )
    low_ram_int8: bool = os.getenv("LOW_RAM_INT8", "true").lower() in (
        "1",
        "true",
        "yes",
    )
    default_duration_sec: float = 6.0
    min_duration_sec: float = 2.0
    max_duration_sec: float = 20.0
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8000"))


settings = Settings()

# Ensure Hugging Face cache stays inside the configured location before transformers imports.
os.environ.setdefault("HF_HOME", settings.hf_home)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
