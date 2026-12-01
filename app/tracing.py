"""Tracing callbacks for the chat and agent graphs: LangSmith and/or Langfuse.

Each is off unless its keys are set. Only the graphs get these callbacks: CV
extraction and job import run without them, so CV text never leaves for a tracer.
"""

import logging
import os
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
