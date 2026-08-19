"""Preprocessing stages that run before embedding.

Anime audio is rarely clean: dialogue sits on top of music and effects, and a
single clip often contains several characters. The full pipeline is:

    raw episode audio
      -> demucs               (separate vocals from BGM/SFX)   [implemented]
      -> pyannote.audio       (diarize into per-speaker turns)  [stub]
      -> voice_id.embedding   (ECAPA-TDNN embedding per segment)
      -> voice_id.store       (Qdrant upsert / search)

Both stages are optional dependency groups (`uv sync --extra separate`,
`--extra diarize`) because they pull heavy dependencies and, for pyannote, a
Hugging Face token with accepted model terms. Keeping them out of the default
install means `uv sync` stays fast for anyone who only wants identification.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .config import SAMPLE_RATE

DEFAULT_MODEL = "htdemucs"
# demucs holds full-length float32 tensors for every source it separates, so
# peak RSS scales with track length: a 2-hour track needs >20 GB and gets
# OOM-killed. Separating in chunks keeps that bounded (~2 GB at 10 minutes).
DEFAULT_CHUNK_SECONDS = 600


class NotImplementedYet(NotImplementedError):
    """Raised by preprocessing stages that are still stubs."""


class SeparationError(RuntimeError):
    """Raised when vocal separation fails."""


def separation_available() -> bool:
    """True if the `separate` extra is installed."""
    try:
        import demucs  # noqa: F401
    except ImportError:
        return False
    return True


def media_duration(path: str | Path) -> float:
    """Duration in seconds via ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise SeparationError(f"ffprobe could not read {path}: {result.stderr.strip()}")
    try:
        return float(result.stdout.strip())
    except ValueError as exc:
        raise SeparationError(f"ffprobe returned no duration for {path}") from exc


def separate_vocals(
    path: str | Path,
    out_dir: str | Path,
    model: str = DEFAULT_MODEL,
    device: str | None = None,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    overwrite: bool = False,
    progress: bool = True,
) -> Path:
    """Strip music and effects with demucs, returning a vocals-only wav.

    The result is 16 kHz mono (all the embedder needs) and covers the whole
    input, so callers can cut clips from it using the original timestamps.

    Long inputs are separated in `chunk_seconds` pieces and stitched back
    together — separating a multi-hour file in one pass exhausts RAM.
    """
    path = Path(path)
    out_dir = Path(out_dir)
    if not path.exists():
        raise SeparationError(f"Media file not found: {path}")
    if not separation_available():
        raise SeparationError("demucs is not installed. Run `uv sync --extra separate`.")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise SeparationError("ffmpeg and ffprobe are required for vocal separation.")

    final = out_dir / f"{path.stem}.vocals.wav"
    if final.exists() and not overwrite:
        return final

    if device is None:
        device = _default_device()
    out_dir.mkdir(parents=True, exist_ok=True)

    duration = media_duration(path)
    starts = _chunk_starts(duration, chunk_seconds)

    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        tmp_dir = Path(tmp)
        stems: list[Path] = []
        for index, start in enumerate(starts):
            if progress:
                print(f"    chunk {index + 1}/{len(starts)} "
                      f"({start / 60:.0f}-{min(start + chunk_seconds, duration) / 60:.0f} min)",
                      flush=True)
            stems.append(_separate_chunk(path, tmp_dir, index, start, chunk_seconds, model, device))
        _concat_to_mono(stems, final)

    if not final.exists():
        raise SeparationError(f"separation produced no output at {final}")
    return final


def _chunk_starts(duration: float, chunk_seconds: float) -> list[float]:
    if chunk_seconds <= 0 or duration <= chunk_seconds:
        return [0.0]
    starts, position = [], 0.0
    while position < duration:
        starts.append(position)
        position += chunk_seconds
    return starts


def _separate_chunk(
    media: Path, tmp_dir: Path, index: int, start: float,
    chunk_seconds: float, model: str, device: str,
) -> Path:
    """Cut one chunk out of the media and run demucs over just that chunk."""
    chunk = tmp_dir / f"chunk_{index:04d}.wav"
    cut = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}",
         "-t", f"{chunk_seconds:.3f}", "-i", str(media),
         "-vn", "-ac", "2", "-ar", "44100", "-y", str(chunk)],
        capture_output=True, text=True,
    )
    if cut.returncode != 0 or not chunk.exists():
        raise SeparationError(f"ffmpeg failed to cut chunk at {start:.0f}s: {cut.stderr.strip()}")

    result = subprocess.run(
        [sys.executable, "-m", "demucs.separate", "-n", model,
         "--two-stems", "vocals", "-d", device, "-o", str(tmp_dir), str(chunk)],
        capture_output=True, text=True,
    )
    stem = tmp_dir / model / chunk.stem / "vocals.wav"
    if result.returncode != 0 or not stem.exists():
        tail = (result.stderr or result.stdout or "").strip().splitlines()
        detail = tail[-1] if tail else f"exit code {result.returncode}"
        raise SeparationError(f"demucs failed on chunk {index}: {detail}")

    # Drop the 44.1 kHz stereo stem as soon as its 16 kHz mono form exists,
    # so disk use stays flat across a long file.
    reduced = tmp_dir / f"vocals_{index:04d}.wav"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(stem),
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-y", str(reduced)],
        capture_output=True, check=True,
    )
    shutil.rmtree(tmp_dir / model / chunk.stem, ignore_errors=True)
    chunk.unlink(missing_ok=True)
    return reduced


def _concat_to_mono(stems: list[Path], dest: Path) -> None:
    """Join chunk stems into one wav, streaming rather than loading them."""
    if len(stems) == 1:
        shutil.move(str(stems[0]), dest)
        return
    listing = stems[0].parent / "concat.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in stems))
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "concat", "-safe", "0",
         "-i", str(listing), "-ac", "1", "-ar", str(SAMPLE_RATE), "-y", str(dest)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise SeparationError(f"ffmpeg failed to join chunks: {result.stderr.strip()}")


def _default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def diarize(path: str | Path, hf_token: str | None = None) -> list[tuple[float, float, str]]:
    """Split audio into (start, end, speaker) turns with pyannote.audio.

    Still a stub. Next step: `uv sync --extra diarize`, accept the terms for
    `pyannote/speaker-diarization-3.1` on Hugging Face, then load it via
    `Pipeline.from_pretrained(..., use_auth_token=hf_token)` and flatten the
    annotation into segment tuples for `embed_waveform` to consume.

    Only needed when you have no per-speaker timings; with speaker-tagged
    subtitles (see scripts/ingest_subtitles.py) the labels come for free.
    """
    raise NotImplementedYet(
        "Diarization is not implemented. Install with `uv sync --extra diarize` "
        "and implement voice_id.preprocess.diarize."
    )
