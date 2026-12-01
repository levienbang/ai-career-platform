import pytest
from qdrant_client import models

from app.retrieval.dense import DenseSearchService
from app.retrieval.qdrant import SearchIndexNotReadyError


def empty_collection(qdrant_client, dimensions, name="jobs"):
    qdrant_client.create_collection(
        name, vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE)
    )


def test_empty_dense_collection_errors_before_embedding(qdrant_client, fake_embedder, monkeypatch):
    empty_collection(qdrant_client, fake_embedder.dimensions)
    monkeypatch.setattr(fake_embedder, "embed_query", lambda _q: pytest.fail("must not embed"))
    with pytest.raises(SearchIndexNotReadyError, match="'jobs' is empty; index jobs first"):
        DenseSearchService(qdrant_client, fake_embedder, "jobs").search("Python")
