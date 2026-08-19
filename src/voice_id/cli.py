"""Typer CLI. Qdrant's own dashboard is the visualization layer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import typer

from .config import MODELS, load_config, model_spec
from .embedding import AudioLoadError, embed_file
from .store import QdrantUnavailable, VoiceStore

app = typer.Typer(
    help="Speaker/voice identification against a Qdrant vector store.",
    no_args_is_help=True,
    add_completion=False,
)


def _fail(message: str) -> typer.Exit:
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


def _store(model: str | None = None, collection: str | None = None) -> VoiceStore:
    try:
        store = VoiceStore(model=model, collection=collection)
        store.ensure_collection()
    except (QdrantUnavailable, RuntimeError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    return store


@app.command()
def enroll(
    label: str = typer.Argument(..., help="Character or speaker name."),
    audio_path: Path = typer.Argument(..., help="Path to an audio clip."),
    model: str = typer.Option(None, help="Embedding model (see `voice-id models`)."),
    collection: str = typer.Option(None, help="Qdrant collection to write to."),
) -> None:
    """Embed a clip and store it under LABEL."""
    try:
        vector = embed_file(audio_path, model=model)
    except AudioLoadError as exc:
        raise _fail(str(exc)) from exc

    store = _store(model, collection)
    payload = {
        "label": label,
        "source_path": str(Path(audio_path).resolve()),
        "enrolled_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        point_id = store.upsert_embedding(vector, payload)
    except QdrantUnavailable as exc:
        raise _fail(str(exc)) from exc

    typer.secho(f"enrolled {label!r} <- {audio_path} (id {point_id})", fg=typer.colors.GREEN)


@app.command()
def identify(
    audio_path: Path = typer.Argument(..., help="Path to the clip to identify."),
    threshold: float = typer.Option(0.65, help="Minimum cosine score to accept a match."),
    top_k: int = typer.Option(5, help="Neighbours to retrieve."),
    model: str = typer.Option(None, help="Embedding model (see `voice-id models`)."),
    collection: str = typer.Option(None, help="Qdrant collection to search."),
) -> None:
    """Find the closest enrolled speaker for a clip."""
    try:
        vector = embed_file(audio_path, model=model)
    except AudioLoadError as exc:
        raise _fail(str(exc)) from exc

    store = _store(model, collection)
    try:
        matches = store.search(vector, top_k=top_k)
    except QdrantUnavailable as exc:
        raise _fail(str(exc)) from exc

    if not matches:
        typer.echo("no match (nothing enrolled yet)")
        raise typer.Exit(code=1)

    best = matches[0]
    if best.score >= threshold:
        typer.secho(f"match: {best.label}  (score {best.score:.4f})", fg=typer.colors.GREEN)
    else:
        typer.secho(
            f"no match — best was {best.label} at {best.score:.4f}, below threshold {threshold:.2f}",
            fg=typer.colors.YELLOW,
        )

    if len(matches) > 1:
        typer.echo("\nnearest neighbours:")
        for m in matches:
            typer.echo(f"  {m.score:.4f}  {m.label}")


@app.command("list-profiles")
def list_profiles(
    collection: str = typer.Option(None, help="Qdrant collection to read."),
    model: str = typer.Option(None, help="Model whose collection to read."),
) -> None:
    """Print every enrolled label with its clip count."""
    store = _store(model, collection)
    try:
        counts = store.label_counts()
    except QdrantUnavailable as exc:
        raise _fail(str(exc)) from exc

    if not counts:
        typer.echo("no profiles enrolled")
        return

    width = max(len(label) for label in counts)
    for label, count in counts.items():
        typer.echo(f"{label.ljust(width)}  {count}")
    typer.echo(f"\n{len(counts)} profile(s), {sum(counts.values())} clip(s)")


@app.command("delete-profile")
def delete_profile(
    label: str = typer.Argument(..., help="Label to remove entirely."),
    collection: str = typer.Option(None, help="Qdrant collection to delete from."),
    model: str = typer.Option(None, help="Model whose collection to delete from."),
) -> None:
    """Delete all clips enrolled under LABEL."""
    store = _store(model, collection)
    try:
        removed = store.delete_label(label)
    except QdrantUnavailable as exc:
        raise _fail(str(exc)) from exc

    if removed == 0:
        typer.secho(f"no points found for label {label!r}", fg=typer.colors.YELLOW)
        return
    typer.secho(f"deleted {removed} point(s) for {label!r}", fg=typer.colors.GREEN)


@app.command("models")
def list_models() -> None:
    """List the selectable embedding models."""
    active = model_spec().key
    for spec in MODELS.values():
        mark = "*" if spec.key == active else " "
        typer.echo(f" {mark} {spec.key:8s} {spec.dim:4d}-dim  {spec.source:40s} {spec.note}")
    typer.echo("\n* = active (set with --model or $VOICE_ID_MODEL)")


@app.command("dashboard-url")
def dashboard_url() -> None:
    """Print the Qdrant dashboard URL for the configured port."""
    typer.echo(load_config().dashboard_url)


if __name__ == "__main__":
    app()
