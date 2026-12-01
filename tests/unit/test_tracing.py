from langchain_core.callbacks import BaseCallbackHandler
from pydantic import SecretStr

from app.config import Settings
from app.graph.builder import CareerAgent
from app.graph.router import RouteDecision
from app.tools.sql_tool import SQLToolResult
from app.tracing import build_agent_callbacks, flush_tracing, langfuse_enabled


class FakeRouter:
    def decide(self, question):
        return RouteDecision(route="sql", sql_scope="all")


class FakeSQL:
    def invoke(self, question, *, job_ids=None):
        return SQLToolResult(
            sql="SELECT COUNT(*) FROM jobs", columns=["count"], rows=[[1]], row_count=1
        )


class UnusedSearch:
    def invoke(self, query, limit=5):
        raise AssertionError("Search should not run")


class RecordingCallback(BaseCallbackHandler):
    def __init__(self):
        self.starts = 0
        self.ends = 0

    def on_chain_start(self, serialized, inputs, **kwargs):
        self.starts += 1

    def on_chain_end(self, outputs, **kwargs):
        self.ends += 1


def test_tracing_is_disabled_without_key():
    settings = Settings(langsmith_tracing=True, langsmith_api_key=None)
    assert build_agent_callbacks(settings) == []


def test_tracing_builds_langsmith_callback_when_enabled(monkeypatch):
    from app import tracing

    monkeypatch.setattr(tracing, "Client", lambda **kwargs: object())
    monkeypatch.setattr(tracing, "LangChainTracer", lambda **kwargs: "fake-tracer")
    settings = Settings(langsmith_tracing=True, langsmith_api_key=SecretStr("test-key"))
    assert build_agent_callbacks(settings) == ["fake-tracer"]


def test_agent_emits_full_graph_trace_without_network():
    callback = RecordingCallback()
    result = CareerAgent(FakeRouter(), FakeSQL(), UnusedSearch(), callbacks=[callback]).invoke(
        "Count jobs"
    )
    assert result.route == "sql"
    assert callback.starts >= 3
    assert callback.ends >= 3


def test_langfuse_is_off_without_both_keys():
    settings = Settings(_env_file=None)
    assert not langfuse_enabled(settings)
    assert not langfuse_enabled(Settings(_env_file=None, langfuse_public_key="pk-lf-x"))
    assert build_agent_callbacks(settings) == []
    flush_tracing(settings)  # a no-op without keys


def test_langfuse_is_on_with_both_keys():
    settings = Settings(
        _env_file=None, langfuse_public_key="pk-lf-x", langfuse_secret_key=SecretStr("sk-lf-x")
    )
    assert langfuse_enabled(settings)


class FakeObservation:
    def __init__(self):
        self.updates: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, **fields):
        self.updates.append(fields)


def _traced(monkeypatch):
    from app import tracing

    started: list[dict] = []
    observation = FakeObservation()

    class Client:
        def start_as_current_observation(self, **fields):
            started.append(fields)
            return observation

    monkeypatch.setattr(tracing, "_langfuse_client", lambda *args: Client())
    settings = Settings(
        _env_file=None, langfuse_public_key="pk-lf-x", langfuse_secret_key=SecretStr("sk-lf-x")
    )
    return settings, started, observation


def test_traced_generation_sends_model_and_usage_but_never_content(monkeypatch):
    from app.tracing import traced_generation

    settings, started, observation = _traced(monkeypatch)

    with traced_generation(settings, "cv_ocr", "gemini-x", pages=1) as trace:
        trace.usage(input=1200, output=300, unused=None)

    assert started == [
        {"name": "cv_ocr", "as_type": "generation", "model": "gemini-x", "metadata": {"pages": 1}}
    ]
    assert observation.updates == [{"usage_details": {"input": 1200, "output": 300}}]


def test_traced_generation_records_the_error_type_and_reraises(monkeypatch):
    import pytest

    from app.tracing import traced_generation

    settings, _, observation = _traced(monkeypatch)

    with pytest.raises(TimeoutError), traced_generation(settings, "embed_query", "m"):
        raise TimeoutError

    assert observation.updates == [{"level": "ERROR", "status_message": "TimeoutError"}]


def test_traced_generation_is_a_no_op_without_keys():
    from app.tracing import traced_generation

    with traced_generation(Settings(_env_file=None), "embed_query", "m") as trace:
        trace.usage(input=5)  # nothing to send to


def test_traced_span_times_a_step_without_a_model(monkeypatch):
    from app.tracing import traced_span

    settings, started, _ = _traced(monkeypatch)

    with traced_span(settings, "pdf_text"):
        pass

    assert started == [{"name": "pdf_text", "as_type": "span", "metadata": None}]
