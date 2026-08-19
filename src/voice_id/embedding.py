"""Speaker embeddings, from a selectable model."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import (
    MIN_TRIMMED_SECONDS,
    SAMPLE_RATE,
    TRIM_TOP_DB,
    ModelSpec,
    load_config,
    model_spec,
)


class AudioLoadError(RuntimeError):
    """Raised when an audio file cannot be read or is unusable."""


class ModelLoadError(RuntimeError):
    """Raised when the selected embedding model cannot be loaded."""


@lru_cache(maxsize=4)
def _encoder(key: str):
    """Load (and cache) the backend for one model key.

    Imported lazily: pulling in torch costs several seconds, and commands like
    `dashboard-url` should not pay for it.
    """
    spec = model_spec(key)
    savedir = load_config().model_dir / spec.key

    if spec.backend == "speechbrain":
        from speechbrain.inference.speaker import EncoderClassifier

        return EncoderClassifier.from_hparams(source=spec.source, savedir=str(savedir))

    if spec.backend == "transformers":
        try:
            from transformers import AutoFeatureExtractor, WavLMForXVector
        except ImportError as exc:
            raise ModelLoadError(
                f"{spec.key} needs transformers. Run `uv sync --extra wavlm`."
            ) from exc

        extractor = AutoFeatureExtractor.from_pretrained(spec.source, cache_dir=str(savedir))
        model = WavLMForXVector.from_pretrained(spec.source, cache_dir=str(savedir)).eval()
        return extractor, model

    raise ModelLoadError(f"Unsupported backend {spec.backend!r} for model {spec.key!r}")


def load_audio(path: str | Path) -> np.ndarray:
    """Read an audio file as mono float32 at the model's sample rate."""
    import librosa

    path = Path(path)
    if not path.exists():
        raise AudioLoadError(f"Audio file not found: {path}")
    try:
        waveform, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    except Exception as exc:  # librosa/soundfile raise a variety of types
        raise AudioLoadError(f"Could not decode audio file {path}: {exc}") from exc

    if waveform.size == 0:
        raise AudioLoadError(f"Audio file {path} is empty")
    if not np.isfinite(waveform).all():
        raise AudioLoadError(f"Audio file {path} contains non-finite samples")
    return waveform.astype(np.float32)


def trim_silence(waveform: np.ndarray, top_db: int = TRIM_TOP_DB) -> np.ndarray:
    """Strip leading/trailing silence, keeping the original if little is left.

    Clips cut from subtitle timings routinely start or end on room tone, and
    that padding drags the embedding away from the speaker.
    """
    import librosa

    trimmed, _ = librosa.effects.trim(waveform, top_db=top_db)
    if trimmed.size < SAMPLE_RATE * MIN_TRIMMED_SECONDS:
        # Trimming ate the clip — it was quiet throughout, so keep the original
        # rather than embedding a fragment.
        return waveform
    return trimmed


def embed_file(path: str | Path, trim: bool = True, model: str | None = None) -> np.ndarray:
    """Embed a single audio clip into a unit-norm speaker vector."""
    return embed_waveform(load_audio(path), trim=trim, model=model)


def embed_waveform(
    waveform: np.ndarray, trim: bool = True, model: str | None = None
) -> np.ndarray:
    import torch

    spec = model_spec(model)
    waveform = np.asarray(waveform, dtype=np.float32)
    if trim:
        waveform = trim_silence(waveform)

    with torch.no_grad():
        if spec.backend == "speechbrain":
            signal = torch.from_numpy(waveform).unsqueeze(0)
            raw = _encoder(spec.key).encode_batch(signal)
        else:
            extractor, net = _encoder(spec.key)
            inputs = extractor([waveform], sampling_rate=SAMPLE_RATE, return_tensors="pt")
            raw = net(**inputs).embeddings

    vector = raw.squeeze().cpu().numpy().astype(np.float32)
    return _normalize(vector, spec)


def _normalize(vector: np.ndarray, spec: ModelSpec) -> np.ndarray:
    if vector.shape != (spec.dim,):
        raise RuntimeError(
            f"Expected a {spec.dim}-dim embedding from {spec.key}, got shape {vector.shape}"
        )
    # Cosine distance in Qdrant normalizes internally, but storing unit vectors
    # keeps raw dot products meaningful too.
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise RuntimeError("Embedding collapsed to a zero vector (silent clip?)")
    return vector / norm
