"""Tracing callbacks for the chat and agent graphs: LangSmith and/or Langfuse.

Each is off unless its keys are set. Only the graphs get these callbacks: CV
extraction and job import run without them, so CV text never leaves for a tracer.
"""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.langchain import LangChainTracer
from langsmith import Client

from app.config import Settings

logger = logging.getLogger(__name__)


def langfuse_enabled(settings: Settings) -> bool:
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key)


@cache
def _langfuse_client(public_key: str, secret_key: str, host: str):
    """One Langfuse client per process; it batches and sends traces in the background."""
    import certifi
    from langfuse import Langfuse

    # Langfuse exports through OpenTelemetry's urllib3 transport, which uses the system CA
    # store; python.org builds on macOS have none (CERTIFICATE_VERIFY_FAILED), unlike
    # requests and httpx, which use certifi. An explicit setting is kept.
    os.environ.setdefault("OTEL_EXPORTER_OTLP_CERTIFICATE", certifi.where())
    return Langfuse(public_key=public_key, secret_key=secret_key, host=host)


def _langsmith(settings: Settings) -> list[BaseCallbackHandler]:
    key = settings.langsmith_api_key.get_secret_value() if settings.langsmith_api_key else ""
    if not settings.langsmith_tracing or not key:
        return []
    try:
        client = Client(api_key=key)
        return [LangChainTracer(project_name=settings.langsmith_project, client=client)]
    except Exception as error:  # tracing must never break a request
        logger.warning("LangSmith tracing disabled (%s)", type(error).__name__)
        return []


def _langfuse(settings: Settings) -> list[BaseCallbackHandler]:
    if not langfuse_enabled(settings):
        return []
    try:
        from langfuse.langchain import CallbackHandler

        _langfuse_client(
            settings.langfuse_public_key,
            settings.langfuse_secret_key.get_secret_value(),
            settings.langfuse_host,
        )
        return [CallbackHandler(public_key=settings.langfuse_public_key)]
    except Exception as error:  # tracing must never break a request
        logger.warning("Langfuse tracing disabled (%s)", type(error).__name__)
        return []


def build_agent_callbacks(settings: Settings) -> list[BaseCallbackHandler]:
    """Callbacks for one graph run; empty when no tracer is configured."""
    return [*_langsmith(settings), *_langfuse(settings)]


def flush_tracing(settings: Settings) -> None:
    """Send buffered Langfuse traces, at shutdown."""
    if not langfuse_enabled(settings):
        return
    try:
        _langfuse_client(
            settings.langfuse_public_key,
            settings.langfuse_secret_key.get_secret_value(),
            settings.langfuse_host,
        ).flush()
    except Exception as error:
        logger.warning("Langfuse flush failed (%s)", type(error).__name__)


class GenerationTrace:
    """What a traced call may record: token counts and metadata, never its input or output."""

    def __init__(self, observation=None) -> None:
        self._observation = observation

    def usage(self, **counts: int | None) -> None:
        details = {key: int(value) for key, value in counts.items() if value}
        if self._observation is not None and details:
            try:
                self._observation.update(usage_details=details)
            except Exception as error:
                logger.warning("Langfuse usage update failed (%s)", type(error).__name__)


@contextmanager
def _traced(
    settings: Settings, name: str, as_type: str, model: str | None, metadata: dict
) -> Iterator[GenerationTrace]:
    if not langfuse_enabled(settings):
        yield GenerationTrace()
        return
    try:
        client = _langfuse_client(
            settings.langfuse_public_key,
            settings.langfuse_secret_key.get_secret_value(),
            settings.langfuse_host,
        )
        fields: dict = {"name": name, "as_type": as_type}
        if model is not None:
            fields["model"] = model
        fields["metadata"] = metadata or None
        observation = client.start_as_current_observation(**fields)
    except Exception as error:  # tracing must never break a request
        logger.warning("Langfuse %s disabled (%s)", as_type, type(error).__name__)
        yield GenerationTrace()
        return
    with observation as traced:
        try:
            yield GenerationTrace(traced)
        except Exception as error:
            traced.update(level="ERROR", status_message=type(error).__name__)
            raise


def traced_generation(settings: Settings, name: str, model: str, **metadata: object):
    """A Langfuse generation for a model call LangChain callbacks do not see (the Gemini SDK,
    embeddings): name, model, latency, token usage, error type. Input and output are never
    sent, so a CV or a query does not leave for the tracer. A no-op without Langfuse keys;
    inside a traced chat turn it nests under it."""
    return _traced(settings, name, "generation", model, metadata)


def traced_span(settings: Settings, name: str, **metadata: object):
    """A timed Langfuse span around a step (name, duration, error type; no content)."""
    return _traced(settings, name, "span", None, metadata)
