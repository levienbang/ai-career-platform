from app.api.search import get_embedding_provider, get_vector_client
from app.retrieval.dense import DenseSearchService
from tests.factories import add_job


def _override_search_dependencies(client, fake_embedder, qdrant_client) -> None:
    client.app.dependency_overrides[get_embedding_provider] = lambda: fake_embedder
    client.app.dependency_overrides[get_vector_client] = lambda: qdrant_client


def test_index_api_makes_jobs_searchable(client, db_session, fake_embedder, qdrant_client) -> None:
    _override_search_dependencies(client, fake_embedder, qdrant_client)
    job = add_job(
        db_session,
        title="Computer Vision Intern",
        description="Analyze images and video.",
        company_name="Vision",
        source_url="https://example.com/api-dense",
    )

    indexed = client.post("/search/index", json={})
    hits = DenseSearchService(qdrant_client, fake_embedder, "jobs").search(
        "image recognition", limit=1
    )

    assert indexed.status_code == 200
    assert indexed.json()["indexed"] == 1
    assert hits[0].job_id == job.id


def test_index_unknown_job_returns_404(client, fake_embedder, qdrant_client) -> None:
    _override_search_dependencies(client, fake_embedder, qdrant_client)

    response = client.post("/search/index", json={"job_id": 999})

    assert response.status_code == 404
    assert response.json() == {"detail": "Job not found"}


def test_index_returns_503_when_qdrant_is_unavailable(client, fake_embedder) -> None:
    class UnavailableQdrant:
        def collection_exists(self, _collection_name):
            raise ConnectionError("offline")

    client.app.dependency_overrides[get_embedding_provider] = lambda: fake_embedder
    client.app.dependency_overrides[get_vector_client] = lambda: UnavailableQdrant()

    response = client.post("/search/index", json={})

    assert response.status_code == 503
    assert response.json() == {"detail": "Qdrant is unavailable"}


def test_index_twice_via_api_keeps_one_point(
    client, db_session, fake_embedder, qdrant_client
) -> None:
    _override_search_dependencies(client, fake_embedder, qdrant_client)
    add_job(
        db_session,
        title="Backend Engineer",
        description="Build APIs.",
        company_name="Backend",
        source_url="https://example.com/api-idempotent",
    )

    assert client.post("/search/index", json={}).status_code == 200
    assert client.post("/search/index", json={}).status_code == 200

    assert qdrant_client.count("jobs", exact=True).count == 1
