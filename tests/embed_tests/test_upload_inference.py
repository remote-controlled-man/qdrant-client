import json
from typing import Any, Generator, Iterator

import httpx
import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, models
from qdrant_client.embed.embedder import Embedder
from qdrant_client.fastembed_common import FastEmbedMisc


@pytest.fixture
def offline_embedding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FastEmbedMisc, "import_fastembed", lambda: None)
    monkeypatch.setattr(
        Embedder, "is_supported_text_model", lambda self, name: name == "test-model"
    )

    def embed(self: Embedder, texts: list[str], **kwargs: Any) -> list[list[float]]:
        embeddings = {"first": [0.0, 1.0], "second": [1.0, 1.0]}
        return [embeddings[text] for text in texts]

    monkeypatch.setattr(Embedder, "embed", embed)


def upload_vectors(client: QdrantClient | AsyncQdrantClient, method: str, order: str) -> None:
    vectors: dict[int, models.VectorStruct] = {
        1: [1.0, 0.0],
        2: models.Document(text="first", model="test-model"),
        3: [2.0, 0.0],
        4: models.Document(text="second", model="test-model"),
    }
    ids = [1, 2, 3, 4] if order == "vector_first" else [2, 1, 4, 3]
    if method == "points":
        points = (models.PointStruct(id=point_id, vector=vectors[point_id]) for point_id in ids)
        client.upload_points("test", points, batch_size=1, wait=True)
    else:
        client.upload_collection(
            "test", (vectors[point_id] for point_id in ids), ids=ids, batch_size=1, wait=True
        )


@pytest.mark.parametrize("method", ["points", "collection"])
@pytest.mark.parametrize("order", ["vector_first", "document_first"])
def test_upload_mixed_inference_stream(offline_embedding: None, method: str, order: str) -> None:
    client = QdrantClient(":memory:")
    try:
        client.create_collection(
            "test", vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT)
        )
        upload_vectors(client, method, order)
        retrieved = client.retrieve("test", [1, 2, 3, 4], with_vectors=True)
        assert {point.id: point.vector for point in retrieved} == {
            1: [1.0, 0.0],
            2: [0.0, 1.0],
            3: [2.0, 0.0],
            4: [1.0, 1.0],
        }
    finally:
        client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["points", "collection"])
@pytest.mark.parametrize("order", ["vector_first", "document_first"])
async def test_async_client_upload_mixed_inference_stream(
    offline_embedding: None, method: str, order: str
) -> None:
    client = AsyncQdrantClient(":memory:")
    try:
        await client.create_collection(
            "test", vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT)
        )
        upload_vectors(client, method, order)
        retrieved = await client.retrieve("test", [1, 2, 3, 4], with_vectors=True)
        assert {point.id: point.vector for point in retrieved} == {
            1: [1.0, 0.0],
            2: [0.0, 1.0],
            3: [2.0, 0.0],
            4: [1.0, 1.0],
        }
    finally:
        await client.close()


def test_remote_upload_sends_numeric_prefix_before_consuming_documents(
    offline_embedding: None,
) -> None:
    received: list[dict[str, Any]] = []

    def upsert(request: httpx.Request) -> httpx.Response:
        received.extend(json.loads(request.content)["points"])
        return httpx.Response(200, json={"result": {"operation_id": 0, "status": "completed"}})

    def vectors() -> Iterator[models.VectorStruct]:
        yield {"dense": [1.0, 0.0]}
        assert [point["id"] for point in received] == [1]
        yield {"dense": models.Document(text="first", model="test-model")}

    client = QdrantClient(
        url="http://example.invalid",
        transport=httpx.MockTransport(upsert),
        check_compatibility=False,
    )
    try:
        client.upload_collection("test", vectors(), ids=[1, 2], batch_size=1, wait=True)
        assert [(point["id"], point["vector"]) for point in received] == [
            (1, {"dense": [1.0, 0.0]}),
            (2, {"dense": [0.0, 1.0]}),
        ]
    finally:
        client.close()


def test_upload_collection_closes_vector_stream_when_ids_end() -> None:
    closed = False

    def vectors() -> Generator[list[float], None, None]:
        nonlocal closed
        try:
            yield [1.0]
            yield [2.0]
            yield [3.0]
        finally:
            closed = True

    client = QdrantClient(":memory:")
    source = vectors()
    try:
        client.create_collection(
            "test", vectors_config=models.VectorParams(size=1, distance=models.Distance.DOT)
        )
        client.upload_collection("test", source, ids=[1, 2], batch_size=1, wait=True)
        assert closed
        assert client.count("test").count == 2
    finally:
        source.close()
        client.close()
