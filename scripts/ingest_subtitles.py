"""Bulk-ingest labelled dialogue from a video + speaker-tagged subtitle file.

Each subtitle cue of the form `Character: line` is cut out of the media with
ffmpeg, embedded, and upserted into Qdrant with the character in the payload —
so the dashboard's Visualize tab can colour the projection by `label`.

    uv run python scripts/ingest_subtitles.py MEDIA SUBTITLES [options]

Requires ffmpeg on PATH. This is a sample/ingest utility, not part of the
identification pipeline itself.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_id.embedding import AudioLoadError, embed_file  # noqa: E402
from voice_id.preprocess import SeparationError, separate_vocals  # noqa: E402
from voice_id.store import QdrantUnavailable, VoiceStore  # noqa: E402

# Matches both SRT-style (00:00:01,050) and VTT-style (00:00:01.050) stamps.
TIME_RE = re.compile(
    r"(\d+):(\d\d):(\d\d)[,.](\d+)\s*-->\s*(\d+):(\d\d):(\d\d)[,.](\d+)"
)
SPEAKER_RE = re.compile(r"^([A-Za-z?'’ ]{1,30}):\s*(.*)")
BATCH = 64

# Crowd/role tags rather than individuals: several different speakers share one
# label, so their centroid describes nobody and drags identification down.
GENERIC_WORDS = {"knight", "knights", "noble", "nobles", "retainers", "guy",
                 "none", "unknown", "guard", "crowd", "all", "both", "everyone"}


def is_generic(label: str) -> bool:
    """True for labels that pool multiple speakers (e.g. "dunkelfelger knights")."""
    if label in {"???", ""}:
        return True
    return any(word in GENERIC_WORDS for word in label.split())


@dataclass
class Cue:
    start: float
    end: float
    speaker: str
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def _seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000


def parse_cues(path: Path) -> list[Cue]:
    """Pull (start, end, speaker, text) out of a speaker-tagged subtitle file."""
    cues: list[Cue] = []
    pending: tuple[float, float] | None = None
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        stamp = TIME_RE.search(line)
        if stamp:
            g = stamp.groups()
            pending = (_seconds(*g[:4]), _seconds(*g[4:]))
            continue
        if pending and line.strip():
            speaker = SPEAKER_RE.match(line.strip())
            if speaker:
                cues.append(
                    Cue(pending[0], pending[1], speaker.group(1).strip().lower(), speaker.group(2).strip())
                )
            # Only the first text line of a cue carries the speaker tag.
            pending = None
    return cues


def extract_clip(media: Path, cue: Cue, dest: Path, pad: float) -> bool:
    """Cut one cue to 16 kHz mono wav. Returns False if ffmpeg produced nothing."""
    start, end = cue.start + pad, cue.end - pad
    if end <= start:
        return False
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error",
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(media),
            "-vn", "-ac", "1", "-ar", "16000", "-y", str(dest),
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        return False
    # A valid non-trivial wav is comfortably larger than a bare header.
    return dest.exists() and dest.stat().st_size > 2000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("media", type=Path, help="Video/audio file (anything ffmpeg reads).")
    parser.add_argument("subtitles", type=Path, help="Speaker-tagged .srt/.vtt file.")
    parser.add_argument("--min-duration", type=float, default=2.0,
                        help="Skip cues shorter than this (ECAPA needs a couple of seconds).")
    parser.add_argument("--max-per-character", type=int, default=100,
                        help="Cap clips per character so the plot stays balanced.")
    parser.add_argument("--min-cues", type=int, default=5,
                        help="Skip characters with fewer usable cues than this.")
    parser.add_argument("--pad", type=float, default=0.15,
                        help="Seconds trimmed off each cue edge; subtitle timings overshoot.")
    parser.add_argument("--source", default=None,
                        help="Value for the `source` payload field (default: media filename).")
    parser.add_argument("--keep-clips", type=Path, default=None,
                        help="Directory to keep the extracted wavs in (default: temp, deleted).")
    parser.add_argument("--separate-vocals", action="store_true",
                        help="Run demucs on the media first and cut clips from the vocals stem "
                             "(needs `uv sync --extra separate`).")
    parser.add_argument("--separated-dir", type=Path, default=Path(".separated"),
                        help="Where demucs output is cached between runs.")
    parser.add_argument("--chunk-seconds", type=float, default=600.0,
                        help="Separate the media in chunks this long; peak memory scales with it.")
    parser.add_argument("--model", default=None,
                        help="Embedding model: ecapa (default), resnet, xvector, wavlm.")
    parser.add_argument("--collection", default=None,
                        help="Qdrant collection (default: $QDRANT_COLLECTION). Each model "
                             "needs its own, since vector sizes differ.")
    parser.add_argument("--keep-generic", action="store_true",
                        help="Keep crowd/role labels like `noble` or `knights` (dropped by default).")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="Additional labels to skip (lowercase).")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be ingested, then stop.")
    args = parser.parse_args()

    for path in (args.media, args.subtitles):
        if not path.exists():
            print(f"error: file not found: {path}", file=sys.stderr)
            return 1

    cues = [c for c in parse_cues(args.subtitles) if c.duration >= args.min_duration]
    if not cues:
        print("error: no usable cues found — is the file speaker-tagged as `Name: line`?", file=sys.stderr)
        return 1

    by_character: dict[str, list[Cue]] = defaultdict(list)
    for cue in cues:
        by_character[cue.speaker].append(cue)

    # Crowd tags and placeholders pool several speakers under one name.
    excluded = {e.lower() for e in args.exclude}
    dropped = [n for n in by_character
               if n in excluded or (not args.keep_generic and is_generic(n))]
    for name in dropped:
        by_character.pop(name)
    selected = {
        name: sorted(items, key=lambda c: -c.duration)[: args.max_per_character]
        for name, items in by_character.items()
        if len(items) >= args.min_cues
    }
    total = sum(len(v) for v in selected.values())

    if dropped:
        print(f"dropped {len(dropped)} non-individual label(s): {', '.join(sorted(dropped))}")
    print(f"{len(cues)} usable cues -> {len(selected)} characters, {total} clips to ingest")
    for name in sorted(selected, key=lambda n: -len(selected[n])):
        print(f"  {name:22s} {len(selected[name]):3d}")
    if args.dry_run:
        return 0

    try:
        store = VoiceStore(model=args.model, collection=args.collection)
        store.ensure_collection()
    except (QdrantUnavailable, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # Separate once on the full media, then cut every clip from the vocals stem.
    clip_source = args.media
    if args.separate_vocals:
        print("separating vocals with demucs (one pass over the whole file)...", flush=True)
        try:
            clip_source = separate_vocals(args.media, args.separated_dir,
                                          chunk_seconds=args.chunk_seconds)
        except SeparationError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"  vocals stem: {clip_source}")

    source = args.source or args.media.name
    ingested_at = datetime.now(timezone.utc).isoformat()
    tmp = tempfile.TemporaryDirectory() if args.keep_clips is None else None
    clip_dir = Path(tmp.name) if tmp else args.keep_clips
    clip_dir.mkdir(parents=True, exist_ok=True)

    batch: list[tuple[Any, dict[str, Any]]] = []
    done = failed = 0
    try:
        for name, items in selected.items():
            slug = re.sub(r"\W+", "_", name)
            for index, cue in enumerate(items):
                clip = clip_dir / f"{slug}_{index:03d}.wav"
                if not extract_clip(clip_source, cue, clip, args.pad):
                    failed += 1
                    continue
                try:
                    vector = embed_file(clip, model=args.model)
                except AudioLoadError:
                    failed += 1
                    continue

                batch.append((vector, {
                    "label": name,
                    "source_path": str(clip.resolve()),
                    "enrolled_at": ingested_at,
                    "source": source,
                    "start": round(cue.start, 3),
                    "end": round(cue.end, 3),
                    "duration": round(cue.duration, 3),
                    "text": cue.text[:200],
                    "vocals_separated": bool(args.separate_vocals),
                    "model": store.spec.key,
                }))
                done += 1

                if len(batch) >= BATCH:
                    store.upsert_batch(batch)
                    batch.clear()
                    print(f"  ... {done}/{total} embedded", flush=True)

        if batch:
            store.upsert_batch(batch)
    except QdrantUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if tmp:
            tmp.cleanup()

    print(f"\ningested {done} clips ({failed} skipped) using model {store.spec.key} "
          f"({store.spec.dim}-dim) into collection {store.collection!r}")
    print(f"visualize: {store.config.dashboard_url}  -> collection "
          f"{store.collection!r} -> Visualize tab -> "
          '{"limit": 500, "color_by": {"payload": "label"}}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
