"""Embed chunks and upsert them into Qdrant; dense search.

Idempotency:
- embeddings are cached per model in data/<video_id>/embeddings.<model>.npz
- point ids are deterministic (uuid5 of video_id/start/end/source), so re-upserting overwrites
- the stage is skipped when Qdrant already holds exactly this video's current point ids
"""

import json
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from videorag.config import Settings
from videorag.models import Chunk, VideoMeta
from videorag.providers.embedder import Embedder

_NS = uuid.UUID("6f1c2e1a-8a51-4c51-9a1e-6d2f0b9a7c11")  # fixed namespace for point ids


def point_id(c: Chunk) -> str:
    return str(uuid.uuid5(_NS, f"{c.video_id}|{c.start_s:.2f}|{c.end_s:.2f}|{c.source}"))


def _video_filter(video_id: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="video_id", match=models.MatchValue(value=video_id))]
    )


class QdrantUnavailable(RuntimeError):
    """Qdrant is not reachable at settings.qdrant_url (usually: Docker/container not running)."""


def get_client(settings: Settings) -> QdrantClient:
    """Connect and fail fast with an actionable message if Qdrant is down."""
    client = QdrantClient(url=settings.qdrant_url, timeout=5)
    try:
        client.get_collections()
    except ResponseHandlingException as e:
        raise QdrantUnavailable(
            f"Cannot reach Qdrant at {settings.qdrant_url} ({e}).\n"
            "Start it with: docker compose up -d   (Docker Desktop must be running)"
        ) from e
    return client


def ensure_collection(client: QdrantClient, settings: Settings, dim: int) -> None:
    name = settings.qdrant_collection
    if client.collection_exists(name):
        have = client.get_collection(name).config.params.vectors.size
        if have != dim:
            raise RuntimeError(
                f"Collection {name!r} has dim={have} but embedder gives dim={dim}. "
                f"Use a different VIDEORAG_QDRANT_COLLECTION per embedding model."
            )
        return
    client.create_collection(
        name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
    )
    # Payload index so filtering by video ("search only this video") stays fast.
    client.create_payload_index(name, "video_id", models.PayloadSchemaType.KEYWORD)


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk.model_validate(d) for d in json.loads(path.read_text())]


def _embeddings(chunks: list[Chunk], embedder: Embedder, cache: Path) -> np.ndarray:
    """Cache is valid only if it was computed for exactly these chunks (same ids, same order)."""
    ids = np.array([point_id(c) for c in chunks])
    if cache.exists():
        with np.load(cache) as z:
            if np.array_equal(z["ids"], ids):
                return z["vecs"]
    vecs = embedder.embed_documents([c.text for c in chunks])
    np.savez(cache, ids=ids, vecs=vecs)
    return vecs


def stage_index(
    meta: VideoMeta, chunks_path: Path, settings: Settings, embedder: Embedder | None = None
) -> tuple[int, bool]:
    """Returns (n_points, did_work)."""
    from videorag.providers.embedder import get_embedder

    chunks = load_chunks(chunks_path)
    client = get_client(settings)
    name = settings.qdrant_collection

    if client.collection_exists(name):
        stored, _ = client.scroll(
            name, scroll_filter=_video_filter(meta.video_id), limit=len(chunks) + 1,
            with_payload=False, with_vectors=False,
        )
        if {str(p.id) for p in stored} == {point_id(c) for c in chunks}:
            return len(stored), False

    embedder = embedder or get_embedder(settings)
    ensure_collection(client, settings, embedder.dim)
    slug = embedder.name.replace("/", "__")
    vecs = _embeddings(chunks, embedder, settings.video_dir(meta.video_id) / f"embeddings.{slug}.npz")

    # Replace this video's points wholesale: chunk boundaries may have changed since last run.
    client.delete(name, points_selector=models.FilterSelector(filter=_video_filter(meta.video_id)))
    points = [
        models.PointStruct(
            id=point_id(c),
            vector=v.tolist(),
            payload={**c.model_dump(), "chunk_index": i, "url": meta.url_at(c.start_s)},
        )
        for i, (c, v) in enumerate(zip(chunks, vecs, strict=True))
    ]
    client.upsert(name, points=points, wait=True)
    return len(points), True


def search(
    query: str,
    k: int,
    settings: Settings,
    embedder: Embedder,
    video_id: str | None = None,
    client: QdrantClient | None = None,
) -> list[models.ScoredPoint]:
    client = client or get_client(settings)
    res = client.query_points(
        settings.qdrant_collection,
        query=embedder.embed_query(query).tolist(),
        limit=k,
        query_filter=_video_filter(video_id) if video_id else None,
        with_payload=True,
    )
    return res.points
