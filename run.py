"""Local server runner for AI Music Generation Studio."""

from __future__ import annotations

import uvicorn

from app.config import settings


def main() -> None:
    print(
        f"Starting AI Music Generation Studio at http://{settings.host}:{settings.port}"
    )
    print(f"Model: {settings.model_id} | CPU threads: {settings.torch_threads}")
    print(f"Hugging Face cache: {settings.hf_home}")
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
