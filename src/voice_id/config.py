"""Environment-driven configuration. Nothing here is hardcoded at a call site."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load the repo-root .env if present; real env vars always win.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

# Every supported model is trained on 16 kHz mono audio.
SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class ModelSpec:
    """One selectable speaker-embedding model."""

    key: str
    source: str
    dim: int
    backend: str  # "speechbrain" or "transformers"
    note: str = ""


MODELS: dict[str, ModelSpec] = {
    "ecapa": ModelSpec("ecapa", "speechbrain/spkrec-ecapa-voxceleb", 192,
                       "speechbrain", "default; fast and strong on short clips"),
    "resnet": ModelSpec("resnet", "speechbrain/spkrec-resnet-voxceleb", 256,
                        "speechbrain", "deeper CNN, slower than ECAPA"),
    "xvector": ModelSpec("xvector", "speechbrain/spkrec-xvect-voxceleb", 512,
                         "speechbrain", "older TDNN baseline"),
    "wavlm": ModelSpec("wavlm", "microsoft/wavlm-base-plus-sv", 512,
                       "transformers", "needs `uv sync --extra wavlm`"),
}
DEFAULT_MODEL_KEY = "ecapa"


def model_spec(key: str | None = None) -> ModelSpec:
    """Look up a model by key, falling back to $VOICE_ID_MODEL then ecapa."""
    key = (key or os.getenv("VOICE_ID_MODEL") or DEFAULT_MODEL_KEY).lower()
    if key not in MODELS:
        raise ValueError(
            f"Unknown model {key!r}. Available: {', '.join(sorted(MODELS))}"
        )
    return MODELS[key]


# Kept for callers that only ever used the default model.
EMBEDDING_DIM = MODELS[DEFAULT_MODEL_KEY].dim
MODEL_SOURCE = MODELS[DEFAULT_MODEL_KEY].source
# Silence trimming: anything this far below peak counts as silence, and a clip
# trimmed below MIN_TRIMMED_SECONDS is used untrimmed instead.
TRIM_TOP_DB = 30
MIN_TRIMMED_SECONDS = 0.3


@dataclass(frozen=True)
class Config:
    qdrant_host: str
    qdrant_port: int
    qdrant_grpc_port: int
    collection: str
    model_dir: Path

    @property
    def dashboard_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}/dashboard"


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def load_config() -> Config:
    return Config(
        qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
        qdrant_port=_int_env("QDRANT_PORT", 6333),
        qdrant_grpc_port=_int_env("QDRANT_GRPC_PORT", 6334),
        collection=os.getenv("QDRANT_COLLECTION", "voices"),
        model_dir=Path(os.getenv("VOICE_ID_MODEL_DIR", ".models/spkrec-ecapa-voxceleb")),
    )
