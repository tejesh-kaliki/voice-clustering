"""Export listenable sample clips per character, for checking labels by ear.

For every label it writes:
  * `typical`  — the medoid, the clip closest to that character's centroid
  * `outlier`  — the clip furthest from it, the most likely mislabel
  * `suspect`  — any clip whose nearest centroid belongs to a *different*
                 character (these are what drive identification errors)

    uv run python scripts/export_samples.py MEDIA --out samples/

Alongside the wavs it writes manifest.csv with timestamps, scores and the
subtitle line, so you can jump straight to the moment in the source.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_id.config import load_config  # noqa: E402
from voice_id.store import QdrantUnavailable, VoiceStore  # noqa: E402


def fetch(store: VoiceStore) -> tuple[np.ndarray, list[dict]]:
    vectors, payloads, offset = [], [], None
    while True:
        points, offset = store.client.scroll(
            store.collection, limit=256, offset=offset,
            with_vectors=True, with_payload=True,
        )
        for point in points:
            vectors.append(point.vector)
            payloads.append(point.payload or {})
        if offset is None:
            break
    return np.asarray(vectors), payloads


def cut(media: Path, start: float, end: float, dest: Path) -> bool:
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
         "-i", str(media), "-vn", "-ac", "1", "-ar", "16000", "-y", str(dest)],
        capture_output=True,
    )
    return result.returncode == 0 and dest.exists()


def stamp(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("media", type=Path, help="The source media the clips came from.")
    parser.add_argument("--collection", default=None, help="Qdrant collection to read.")
    parser.add_argument("--model", default=None, help="Model whose collection to read.")
    parser.add_argument("--out", type=Path, default=Path("samples"), help="Output directory.")
    parser.add_argument("--max-suspects", type=int, default=3,
                        help="Cap on `suspect` clips exported per character.")
    args = parser.parse_args()

    if not args.media.exists():
        print(f"error: media not found: {args.media}", file=sys.stderr)
        return 1
    try:
        store = VoiceStore(model=args.model, collection=args.collection)
        vectors, payloads = fetch(store)
    except (QdrantUnavailable, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not len(vectors):
        print("error: collection is empty", file=sys.stderr)
        return 1

    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    labels = np.array([p.get("label", "?") for p in payloads])

    names = sorted(set(labels))
    centroids = {}
    for name in names:
        c = vectors[labels == name].mean(0)
        centroids[name] = c / np.linalg.norm(c)
    matrix = np.stack([centroids[n] for n in names])

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    per_label: dict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(labels):
        per_label[name].append(i)

    for name in names:
        idx = np.array(per_label[name])
        own = vectors[idx] @ centroids[name]
        order = np.argsort(-own)
        picks = {"typical": [int(idx[order[0]])], "outlier": [int(idx[order[-1]])]}

        # Clips that a nearest-centroid classifier would hand to someone else.
        suspects = []
        for j in idx:
            sims = matrix @ vectors[j]
            winner = names[int(np.argmax(sims))]
            if winner != name:
                suspects.append((float(sims.max() - (vectors[j] @ centroids[name])), int(j), winner))
        suspects.sort(reverse=True)
        picks["suspect"] = [j for _, j, _ in suspects[: args.max_suspects]]
        stolen = {j: w for _, j, w in suspects}

        slug = re.sub(r"\W+", "_", name)
        for kind, indices in picks.items():
            for j in indices:
                payload = payloads[j]
                start, end = float(payload["start"]), float(payload["end"])
                dest = args.out / f"{slug}__{kind}__{stamp(start)}.wav"
                if not cut(args.media, start, end, dest):
                    continue
                rows.append({
                    "label": name,
                    "kind": kind,
                    "at": stamp(start),
                    "start": f"{start:.2f}",
                    "end": f"{end:.2f}",
                    "sim_to_own": f"{float(vectors[j] @ centroids[name]):.3f}",
                    "closest_other": stolen.get(j, ""),
                    "text": payload.get("text", ""),
                    "file": dest.name,
                })

    manifest = args.out / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    flagged = [r for r in rows if r["kind"] == "suspect"]
    print(f"wrote {len(rows)} clips for {len(names)} characters -> {args.out}/")
    print(f"manifest: {manifest}")
    print(f"\n{len(flagged)} clip(s) whose voice matches a different character:")
    for r in sorted(flagged, key=lambda r: r["label"]):
        print(f"  {r['label']:18s} @{r['at']:9s} -> sounds like {r['closest_other']:18s} \"{r['text'][:60]}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
