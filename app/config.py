from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    skill_data_dir: Path = Path("data/taxonomy")
    skill_alias_learning: bool = True
    skill_alias_auto_confidence: float = Field(default=0.9, ge=0.5, le=1.0)
    # Keeping a name as its own skill is low risk, so it needs less certainty than a merge.
    skill_alias_new_confidence: float = Field(default=0.7, ge=0.5, le=1.0)
    skill_alias_batch_size: int = Field(default=40, ge=1, le=100)
    embedding_batch_size: int = Field(default=20, ge=1, le=100)
    embedding_requests_per_minute: int = Field(default=0, ge=0, le=1000)
    embedding_max_retries: int = Field(default=5, ge=0, le=10)
    embedding_retry_base_seconds: float = Field(default=20, ge=1, le=300)

    @field_validator("skill_data_dir", mode="before")
    @classmethod
    def default_skill_data_dir(cls, value):
        return value or Path("data/taxonomy")

    database_url: str = "postgresql+psycopg://career:career@localhost:5432/career"
    readonly_database_url: str | None = None
    deepseek_api_key: SecretStr | None = None
    deepseek_model: str = Field(default="deepseek-v4-flash", min_length=1)
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_structured_output_method: Literal["function_calling", "json_mode"] = "function_calling"
    # deepseek-v4-flash thinks by default, and thinking mode rejects forced tool calls.
    deepseek_thinking: Literal["enabled", "disabled"] = "disabled"
    # Backup chat model when a DeepSeek call fails at runtime (timeout, rate limit, 5xx,
    # unparseable output): an open model on Amazon Bedrock through its OpenAI-compatible
    # Mantle API, authenticated with a Bedrock API key.
    llm_fallback: Literal["none", "bedrock"] = "none"
    # Model for the conversation in /agent/chat. The agent it calls (router, SQL,
    # reranker, extraction) keeps LLM_PROVIDER. "bedrock" = Qwen, with DeepSeek as backup.
    chat_provider: Literal["deepseek", "bedrock"] = "deepseek"
    # Token budget for one chat model call; the oldest turns are dropped to fit it.
    chat_context_tokens: int = Field(default=100_000, ge=16_000, le=200_000)
    # Primary model for the agent's calls. "bedrock" sends them to BEDROCK_MODEL (benchmarks).
    llm_provider: Literal["deepseek", "bedrock"] = "deepseek"
    bedrock_model: str = Field(default="qwen.qwen3-235b-a22b-2507", min_length=1)
    bedrock_region: str = "us-east-1"
    bedrock_structured_output_method: Literal["function_calling", "json_schema"] = (
        "function_calling"
    )
    aws_bearer_token_bedrock: SecretStr | None = None
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_batch_size: int = Field(default=8, ge=1, le=25)
    llm_requests_per_minute: int = Field(default=0, ge=0, le=1000)
    llm_structured_fast_path: bool = True
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    agent_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    agent_max_retries: int = Field(default=1, ge=0, le=5)
    agent_search_limit: int = Field(default=5, ge=1, le=20)
    agent_tool_max_retries: int = Field(default=1, ge=0, le=2)
    sql_max_rows: int = Field(default=100, ge=1, le=1_000)
    # Rewrites after the validator or PostgreSQL rejects the generated SQL (0 = none).
    sql_max_repairs: int = Field(default=2, ge=0, le=3)
    sql_statement_timeout_ms: int = Field(default=3_000, ge=100, le=30_000)
    embedding_provider: str = "google"
    embedding_model: str = "gemini-embedding-001"
    embedding_api_key: SecretStr | None = None
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    hybrid_candidate_limit: int = Field(default=20, ge=2, le=100)
    rrf_k: int = Field(default=60, ge=1, le=1_000)
    reranker_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    reranker_max_retries: int = Field(default=1, ge=0, le=5)
    reranker_max_candidates: int = Field(default=10, ge=2, le=50)
    reranker_provider: Literal["llm", "cross_encoder"] = "llm"
    # When the primary reranker fails at request time (timeout, bad or missing IDs):
    # cross_encoder tries the local model, then keeps hybrid order; hybrid keeps hybrid
    # order; none returns the error (HTTP 503). Configuration errors always surface.
    reranker_fallback: Literal["cross_encoder", "hybrid", "none"] = "cross_encoder"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_max_length: int = Field(default=512, ge=64, le=8192)
    reranker_batch_size: int = Field(default=8, ge=1, le=64)
    # 0 scores each job as one passage (truncated at max length); >0 splits long jobs
    # into header-prefixed sentence windows of this many words and keeps the best chunk.
    reranker_chunk_words: int = Field(default=0, ge=0, le=2_000)
    reranker_chunk_overlap_words: int = Field(default=40, ge=0, le=500)
    reranker_max_chunks: int = Field(default=4, ge=1, le=16)
    # Empty picks automatically (CUDA, then Apple MPS, then CPU).
    reranker_device: str | None = None
    keyword_tokenizer: Literal["regex", "pyvi"] = "regex"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "jobs"
    qdrant_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    max_import_bytes: int = Field(default=1_000_000, gt=0, le=10_000_000)
    max_cv_bytes: int = Field(default=2_000_000, gt=0, le=10_000_000)
    max_cv_pages: int = Field(default=5, ge=1, le=20)
    cv_match_candidates: int = Field(default=50, ge=1, le=200)
    cv_match_semantic_weight: float = Field(default=0.6, ge=0, le=1)
    # "No matching job" gates, calibrated in evaluation/evaluate_abstain.py. The platform
    # holds IT jobs only, so without them a chef query or a nurse CV still gets the
    # nearest IT jobs. A CV needs this many skills from the job taxonomy (IT CVs had 7-12,
    # non-IT 0-2); a reranked job needs this LLM relevance (drops 2/71 relevant jobs and
    # 9/16 irrelevant ones). 0 turns a gate off.
    cv_match_min_skills: int = Field(default=3, ge=0, le=20)
    search_min_relevance: float = Field(default=0.3, ge=0, le=1)
    # Public deployment guards; unset/0 keeps local development open.
    admin_api_key: str | None = None
    # Shared by the chat app and the API: required on routes that read or write a user's
    # saved profile, and on /agent/chat when it names a user. Unset in local development.
    chat_service_key: str | None = None
    public_rate_limit_per_minute: int = Field(default=0, ge=0, le=1000)
    public_daily_limit: int = Field(default=0, ge=0, le=100_000)
    cv_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    # OCR scanned CVs (no text layer) with a Gemini vision model, using EMBEDDING_API_KEY.
    # The scanned PDF is sent to Google; set false to refuse scanned CVs instead.
    cv_ocr_enabled: bool = True
    cv_ocr_model: str = "gemini-3.5-flash-lite"
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "ai-career-platform"
    # Langfuse Cloud tracing of the chat and agent graphs (prompts, tool calls, tokens,
    # latency, cost). Off without both keys. CV extraction is never traced.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    @field_validator("deepseek_model")
    @classmethod
    def validate_chat_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("DEEPSEEK_MODEL must not be empty")
        return value.strip()

    @field_validator("deepseek_base_url")
    @classmethod
    def validate_chat_url(cls, value: str) -> str:
        from pydantic import HttpUrl

        HttpUrl(value)
        return value.strip()

    @model_validator(mode="after")
    def require_public_guards(self) -> "Settings":
        """Refuse to start a production server that anyone could use to spend paid calls."""
        if self.app_env != "production":
            return self
        missing = [
            name
            for name, value in (
                ("ADMIN_API_KEY", self.admin_api_key),
                ("PUBLIC_RATE_LIMIT_PER_MINUTE", self.public_rate_limit_per_minute),
                ("PUBLIC_DAILY_LIMIT", self.public_daily_limit),
            )
            if not value
        ]
        if missing:
            raise ValueError(f"APP_ENV=production requires {', '.join(missing)}")
        return self

    @model_validator(mode="after")
    def require_chunk_overlap_below_size(self) -> "Settings":
        if self.reranker_chunk_words and (
            self.reranker_chunk_overlap_words >= self.reranker_chunk_words
        ):
            raise ValueError("RERANKER_CHUNK_OVERLAP_WORDS must be below RERANKER_CHUNK_WORDS")
        return self

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
