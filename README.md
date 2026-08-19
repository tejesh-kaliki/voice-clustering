# voice-id

Speaker/voice identification for anime character voice matching.

Clips are embedded with SpeechBrain's ECAPA-TDNN model
(`speechbrain/spkrec-ecapa-voxceleb`, 192-dim) and stored in a local Qdrant
instance. There is no web UI here on purpose — Qdrant's own dashboard already
does cluster visualization (UMAP/t-SNE), so the interface is **CLI + Qdrant
dashboard**.

## Setup

```bash
cp .env.example .env      # adjust ports if 6333/6334 are taken
uv sync                   # creates .venv and installs deps
docker compose up -d      # starts Qdrant on ${QDRANT_PORT}
```

`docker compose` reads the same `.env`, so changing `QDRANT_PORT` there moves
both the container port and the client. `.env` is gitignored; `.env.example` is
the committed template.

Qdrant data lives in the named volume `qdrant_storage`, so collections survive
`docker compose down` (use `down -v` if you really want a clean slate).

The Qdrant server image (`v1.19.0`) is pinned to match the `qdrant-client`
version in `pyproject.toml` — the client warns when the major/minor drift apart.
If you bump one, bump the other. Note that Qdrant only migrates storage one
minor version at a time: jumping several minors at once makes the container
crashloop on startup with a "Failed to read segment state" panic, and the fix is
either a stepwise upgrade or `docker compose down -v` to start from an empty
volume (which discards enrolled vectors).

Check it's up:

```bash
docker compose ps         # qdrant should be (healthy)
```

The `voices` collection (cosine, 192-dim, with an indexed `label` payload
field) is created automatically on the first command that touches Qdrant.

## CLI

Run either through uv or the installed `voice-id` script:

```bash
uv run voice-id --help
```

```bash
# Enroll clips — repeat with several clips per character for better accuracy
uv run voice-id enroll "Rem" clips/rem_01.wav
uv run voice-id enroll "Rem" clips/rem_02.wav
uv run voice-id enroll "Megumin" clips/megumin_01.wav

# Identify an unknown clip
uv run voice-id identify clips/unknown.wav
uv run voice-id identify clips/unknown.wav --threshold 0.75 --top-k 10

# Inspect / manage profiles
uv run voice-id list-profiles
uv run voice-id delete-profile "Megumin"

# Where to look at the clusters
uv run voice-id dashboard-url
```

Scores are cosine similarity in `[-1, 1]`. `0.65` is a reasonable starting
threshold for clean, single-speaker clips of a few seconds; raise it if you get
false matches, lower it if genuine matches are being rejected.

Any audio format `librosa`/`soundfile` can read works (wav, flac, ogg, mp3 with
ffmpeg present); everything is resampled to 16 kHz mono internally.

## Bulk ingest from subtitles

If you have a video plus a speaker-tagged subtitle file (cues written as
`Character: line`), `scripts/ingest_subtitles.py` cuts every cue out with
ffmpeg, embeds it, and upserts it with the character name as the `label`
payload — which is exactly what the dashboard needs to colour a projection.

```bash
# See what would be ingested, without touching Qdrant or running ffmpeg
uv run python scripts/ingest_subtitles.py media.mkv subs.vtt --dry-run

uv run python scripts/ingest_subtitles.py media.mkv subs.vtt \
    --min-duration 2.0 --max-per-character 40
```

Useful flags: `--min-duration` (drop clips too short for a stable embedding),
`--max-per-character` (keeps the plot from being swamped by the lead role),
`--min-cues` (skip bit-parts), `--pad` (subtitle timings usually overshoot the
speech at both edges), `--keep-clips DIR` (keep the wavs instead of using a
temp dir). Requires `ffmpeg` on PATH.

### Vocal separation

Drama-CD and episode audio has music and effects mixed under the dialogue.
`--separate-vocals` runs demucs over the whole file once and cuts every clip
from the vocals stem instead of the raw mix:

```bash
uv sync --extra separate
uv run python scripts/ingest_subtitles.py media.mkv subs.vtt --separate-vocals
```

The separated stem is cached in `.separated/` (override with `--separated-dir`)
and reused on later runs, so you pay the demucs pass only once per file. It
uses the GPU automatically when torch reports CUDA, otherwise CPU.

Alongside `label`, each point carries `source`, `start`, `end`, `duration` and
the line's `text`, so you can click a point in the dashboard and see which line
of dialogue it was.

## Qdrant dashboard

Open <http://localhost:6333/dashboard> (or whatever `QDRANT_PORT` you set —
`voice-id dashboard-url` prints the right one).

1. Pick the `voices` collection.
2. Open the **Visualize** tab.
3. Run this to project the embeddings and colour each point by character:

   ```json
   {
     "limit": 500,
     "color_by": { "payload": "label" }
   }
   ```

Because `label` is an indexed keyword field you can also filter the projection,
e.g. to compare two characters:

```json
{
  "limit": 500,
  "color_by": { "payload": "label" },
  "filter": { "should": [
    { "key": "label", "match": { "value": "Rem" } },
    { "key": "label", "match": { "value": "Megumin" } }
  ]}
}
```

Well-separated blobs mean your enrollment set is healthy; overlapping blobs mean
the clips are too noisy or too short.

## Layout

```
src/voice_id/
├── config.py       env-driven settings (ports, collection, model cache dir)
├── embedding.py    embed_file(path) -> 192-dim unit vector (ECAPA-TDNN)
├── store.py        Qdrant wrapper: collection setup, upsert, search, delete
├── preprocess.py   stubs only — diarization + vocal separation (see below)
└── cli.py          typer app
```

## Next step: diarization & vocal separation

`preprocess.py` holds documented stubs for the two heavier stages that a real
episode-audio pipeline needs:

- **demucs** — strip background music and effects before embedding.
- **pyannote.audio** — split multi-speaker audio into per-speaker turns.

Both are optional extras rather than core dependencies, because they pin
specific torch builds and pyannote additionally needs a Hugging Face token with
the model terms accepted — neither should block initial setup.

```bash
uv sync --extra separate    # demucs
uv sync --extra diarize     # pyannote.audio
```

Target pipeline: `raw audio -> demucs -> pyannote -> embedding -> Qdrant`.

## Troubleshooting

- **`Could not reach Qdrant at localhost:6333`** — `docker compose up -d`, and
  check `QDRANT_PORT` in `.env` matches what the container published.
- **`Could not decode audio file ...`** — unsupported/corrupt file; for mp3 make
  sure `ffmpeg` is installed.
- **First run is slow** — the ECAPA-TDNN weights (~80 MB) download once into
  `VOICE_ID_MODEL_DIR` (`.models/` by default, gitignored).
