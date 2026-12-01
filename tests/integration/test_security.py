import pytest

from app.api.agent import get_chatbot
from app.config import Settings, get_settings
from app.graph.chatbot import ChatRunResult
from app.security import paid_call_limiter


class FakeChatbot:
    def invoke(self, message, history, profile=None) -> ChatRunResult:
        return ChatRunResult(answer="ok", latency_ms=1)


@pytest.fixture
def configure(client):
    paid_call_limiter.reset()

    def apply(**values):
        settings = Settings(_env_file=None, **values)
        client.app.dependency_overrides[get_settings] = lambda: settings
        client.app.dependency_overrides[get_chatbot] = lambda: FakeChatbot()
        return client

    yield apply
    paid_call_limiter.reset()


def test_import_is_open_when_no_admin_key_is_configured(configure):
    client = configure()
    # Past the guard: later checks (no file, no model key in tests) answer instead.
    assert client.post("/jobs/import").status_code != 401


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_import_and_index_require_the_admin_key(configure, headers):
    client = configure(admin_api_key="secret")
    assert client.post("/jobs/import", headers=headers).status_code == 401
    assert client.post("/search/index", json={}, headers=headers).status_code == 401


def test_correct_admin_key_passes_the_guard(configure):
    client = configure(admin_api_key="secret")
    response = client.post("/jobs/import", headers={"X-API-Key": "secret"})
    assert response.status_code != 401


def test_paid_routes_are_limited_per_minute(configure):
    client = configure(public_rate_limit_per_minute=2)
    body = {"message": "Có bao nhiêu job?"}
    assert client.post("/agent/chat", json=body).status_code == 200
    assert client.post("/agent/chat", json=body).status_code == 200
    limited = client.post("/agent/chat", json=body)
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    # Free routes stay unlimited.
    for _ in range(3):
        assert client.get("/health").status_code == 200


def test_paid_routes_are_unlimited_by_default(configure):
    client = configure()
    for _ in range(5):
        response = client.post("/agent/chat", json={"message": "Có bao nhiêu job?"})
        assert response.status_code == 200
