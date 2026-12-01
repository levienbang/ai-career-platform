from typing import Annotated, NoReturn

from fastapi import APIRouter, Depends, HTTPException, status
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.session import get_db
from app.retrieval.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingProvider,
    EmbeddingServiceError,
    build_embedding_provider,
)
from app.retrieval.qdrant import (
    CollectionConfigurationError,
    IndexedJobNotFoundError,
    QdrantJobIndex,
    SearchIndexNotReadyError,
    VectorStoreUnavailableError,
    build_qdrant_client,
)
from app.schemas.search import (
    IndexRequest,
    IndexResponse,
)
from app.security import AdminKey

router = APIRouter(prefix="/search", tags=["search"])
DbSession = Annotated[Session, Depends(get_db)]


def get_embedding_provider(
    settings: Annotated[Settings, Depends(get_settings)],
) -> EmbeddingProvider:
    try:
        return build_embedding_provider(settings)
    except EmbeddingConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error


def get_vector_client(
    settings: Annotated[Settings, Depends(get_settings)],
) -> QdrantClient:
    return build_qdrant_client(settings.qdrant_url, settings.qdrant_timeout_seconds)


EmbeddingDependency = Annotated[EmbeddingProvider, Depends(get_embedding_provider)]
QdrantDependency = Annotated[QdrantClient, Depends(get_vector_client)]
SettingsDependency = Annotated[Settings, Depends(get_settings)]


def _raise_retrieval_http_error(error: Exception) -> NoReturn:
    if isinstance(error, IndexedJobNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Job not found"
        ) from error
    if isinstance(error, SearchIndexNotReadyError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error
    if isinstance(error, CollectionConfigurationError):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    if isinstance(error, (EmbeddingServiceError, VectorStoreUnavailableError)):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error
    raise error


@router.post("/index", response_model=IndexResponse, dependencies=[AdminKey])
def index_jobs(
    request: IndexRequest,
    db: DbSession,
    embedder: EmbeddingDependency,
    client: QdrantDependency,
    settings: SettingsDependency,
) -> IndexResponse:
    index = QdrantJobIndex(client, embedder, settings.qdrant_collection, settings=settings)
    try:
        result = (
            index.index_job(db, request.job_id)
            if request.job_id is not None
            else index.index_all(db)
        )
    except Exception as error:
        _raise_retrieval_http_error(error)
    return IndexResponse(
        collection=settings.qdrant_collection,
        indexed=result.indexed,
        deleted=result.deleted,
    )
