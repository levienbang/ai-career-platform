from typing import Literal, Protocol

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.retrieval.types import SearchHit


class SearchBackend(Protocol):
    def search(self, query: str, *, limit: int = 5) -> list[SearchHit]: ...


class SearchToolInput(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=20)


class SearchToolJob(BaseModel):
    job_id: int
    score: float
    title: str
    company: str | None
    location: str | None
    employment_type: str | None
    experience_years_min: int | None
    required_skills: list[str]
    preferred_skills: list[str]
    evidence: str


class SearchToolResult(BaseModel):
    query: str
    jobs: list[SearchToolJob]
    reranker: Literal["llm", "cross_encoder", "none"] | None = None
    reranker_fallback: bool = False
    # Jobs the LLM reranker scored under SEARCH_MIN_RELEVANCE, removed from ``jobs``.
    low_relevance_dropped: int = 0


def drop_low_relevance(result: SearchToolResult, min_relevance: float) -> SearchToolResult:
    """Remove jobs the LLM reranker scored under ``min_relevance``.

    Only LLM relevance is on a calibrated 0..1 scale; cross-encoder logits and hybrid
    RRF scores are not, so their results pass through unchanged.
    """
    if result.reranker != "llm" or min_relevance <= 0:
        return result
    kept = [job for job in result.jobs if job.score >= min_relevance]
    return result.model_copy(
        update={"jobs": kept, "low_relevance_dropped": len(result.jobs) - len(kept)}
    )


class RerankedJobSearchTool:
    """Thin tool wrapper around the existing reranked hybrid retrieval service."""

    def __init__(self, backend: SearchBackend) -> None:
        self.backend = backend

    def invoke(self, query: str, limit: int = 5) -> SearchToolResult:
        hits = self.backend.search(query, limit=limit)
        return SearchToolResult(
            query=query,
            jobs=[
                SearchToolJob.model_validate({**hit.__dict__, "evidence": hit.document_text})
                for hit in hits
            ],
        )

    def as_langchain_tool(self) -> StructuredTool:
        return StructuredTool.from_function(
            func=self.invoke,
            name="reranked_job_search",
            description="Find relevant jobs with existing hybrid retrieval and reranking.",
            args_schema=SearchToolInput,
        )
