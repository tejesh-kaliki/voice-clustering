"""Qdrant wrapper: collection lifecycle, upserts, search, profile management."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from collections.abc import Iterator
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from .config import Config, load_config, model_spec

LABEL_FIELD = "label"


class QdrantUnavailable(RuntimeError):
    """Raised when Qdrant cannot be reached."""


@dataclass(frozen=True)
class Match:
    id: str
    score: float
    payload: dict[str, Any]

    @property
    def label(self) -> str:
        return str(self.payload.get(LABEL_FIELD, "<unlabeled>"))


class VoiceStore:
    def __init__(
        self,
        config: Config | None = None,
        model: str | None = None,
        collection: str | None = None,
    ) -> None:
        self.config = config or load_config()
        self.spec = model_spec(model)
        # Vectors from different models are not comparable and differ in size,
        # so each model needs its own collection.
        self.collection = collection or self.config.collection
        self.client = QdrantClient(
            host=self.config.qdrant_host,
            port=self.config.qdrant_port,
            timeout=10.0,
        )

    # -- lifecycle ---------------------------------------------------------

    def ensure_collection(self) -> None:
        """Create the collection and the `label` payload index if missing."""
        try:
            exists = self.client.collection_exists(self.collection)
        except Exception as exc:
            raise self._unreachable(exc) from exc

        if exists:
            info = self.client.get_collection(self.collection)
            existing = info.config.params.vectors.size
            if existing != self.spec.dim:
                raise RuntimeError(
                    f"Collection {self.collection!r} holds {existing}-dim vectors but "
                    f"model {self.spec.key!r} produces {self.spec.dim}-dim. Use a "
                    f"different collection (e.g. {self.collection}_{self.spec.key})."
                )
        else:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=self.spec.dim,
                    distance=models.Distance.COSINE,
                ),
            )

        # Indexing `label` lets the dashboard's Visualize tab colour/filter by it.
        try:
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name=LABEL_FIELD,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        except Exception:
            # Already indexed — Qdrant returns a conflict, which is fine.
            pass

    # -- writes ------------------------------------------------------------

    def upsert_embedding(self, vector: np.ndarray, payload: dict[str, Any]) -> str:
        point_id = str(uuid.uuid4())
        try:
            self.client.upsert(
                collection_name=self.collection,
                points=[
                    models.PointStruct(
                        id=point_id,
                        vector=[float(v) for v in np.asarray(vector).ravel()],
                        payload=payload,
                    )
                ],
            )
        except Exception as exc:
            raise self._unreachable(exc) from exc
        return point_id

    def upsert_batch(self, items: list[tuple[np.ndarray, dict[str, Any]]]) -> list[str]:
        """Upsert many (vector, payload) pairs in one request."""
        points, ids = [], []
        for vector, payload in items:
            point_id = str(uuid.uuid4())
            ids.append(point_id)
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=[float(v) for v in np.asarray(vector).ravel()],
                    payload=payload,
                )
            )
        if not points:
            return []
        try:
            self.client.upsert(collection_name=self.collection, points=points)
        except Exception as exc:
            raise self._unreachable(exc) from exc
        return ids

    def delete_label(self, label: str) -> int:
        """Delete every point carrying `label`. Returns how many were removed."""
        count = self.count_label(label)
        if count == 0:
            return 0
        try:
            self.client.delete(
                collection_name=self.collection,
                points_selector=models.FilterSelector(filter=_label_filter(label)),
            )
        except Exception as exc:
            raise self._unreachable(exc) from exc
        return count

    # -- reads -------------------------------------------------------------

    def search(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        query_filter: models.Filter | None = None,
    ) -> list[Match]:
        try:
            response = self.client.query_points(
                collection_name=self.collection,
                query=[float(v) for v in np.asarray(vector).ravel()],
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            )
        except Exception as exc:
            raise self._unreachable(exc) from exc
        return [
            Match(id=str(p.id), score=float(p.score), payload=p.payload or {})
            for p in response.points
        ]

    def count_label(self, label: str) -> int:
        try:
            return self.client.count(
                collection_name=self.collection,
                count_filter=_label_filter(label),
                exact=True,
            ).count
        except Exception as exc:
            raise self._unreachable(exc) from exc

    def label_counts(self) -> dict[str, int]:
        """Distinct labels and how many clips are enrolled under each."""
        counts: dict[str, int] = {}
        for payload in self._iter_payloads():
            label = str(payload.get(LABEL_FIELD, "<unlabeled>"))
            counts[label] = counts.get(label, 0) + 1
        return dict(sorted(counts.items()))

    def _iter_payloads(self) -> Iterator[dict[str, Any]]:
        offset = None
        while True:
            try:
                points, offset = self.client.scroll(
                    collection_name=self.collection,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            except Exception as exc:
                raise self._unreachable(exc) from exc
            for point in points:
                yield point.payload or {}
            if offset is None:
                return

    # -- errors ------------------------------------------------------------

    def _unreachable(self, exc: Exception) -> Exception:
        if isinstance(exc, QdrantUnavailable):
            return exc
        message = str(exc)
        if "Not found" in message or "doesn't exist" in message:
            return RuntimeError(
                f"Collection {self.collection!r} is missing. "
                "Run any enroll command once to create it."
            )
        return QdrantUnavailable(
            f"Could not reach Qdrant at {self.config.qdrant_host}:{self.config.qdrant_port} "
            f"({exc.__class__.__name__}: {message}). Is `docker compose up -d` running?"
        )


def _label_filter(label: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key=LABEL_FIELD, match=models.MatchValue(value=label)
            )
        ]
    )
