from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.session import get_db
from app.graph.builder import CareerAgent
from app.graph.chatbot import CareerChatbot, build_chatbot
from app.graph.factory import build_career_agent
from app.graph.router import (
    AgentRouterConfigurationError,
    QuestionRouter,
    build_question_router,
)
from app.llm import ChatModelConfigurationError
from app.profiles.service import ProfileService
from app.profiles.tools import UserProfileTools
from app.schemas.agent import (
    ChatRequest,
    ChatResponse,
)
from app.security import PaidCallLimit, require_service_key

router = APIRouter(tags=["agent"])


def get_question_router(
    settings: Annotated[Settings, Depends(get_settings)],
) -> QuestionRouter:
    try:
        return build_question_router(settings)
    except AgentRouterConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error


def get_career_agent(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    question_router: Annotated[QuestionRouter, Depends(get_question_router)],
) -> CareerAgent:
    return build_career_agent(db, settings, question_router)


def get_chatbot(
    agent: Annotated[CareerAgent, Depends(get_career_agent)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> CareerChatbot:
    try:
        return build_chatbot(agent, settings)
    except ChatModelConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error


def _dense_search(settings: Settings):
    from app.retrieval.dense import DenseSearchService
    from app.retrieval.embeddings import build_embedding_provider
    from app.retrieval.qdrant import build_qdrant_client

    client = build_qdrant_client(settings.qdrant_url, settings.qdrant_timeout_seconds)
    return DenseSearchService(
        client, build_embedding_provider(settings), settings.qdrant_collection
    )


@router.post("/agent/chat", response_model=ChatResponse, dependencies=[PaidCallLimit])
def agent_chat(
    request: ChatRequest,
    chatbot: Annotated[CareerChatbot, Depends(get_chatbot)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    x_service_key: Annotated[str | None, Header()] = None,
) -> ChatResponse:
    """One chat turn: the chat model answers directly or calls a tool for data.

    The client sends the earlier turns as text; the API keeps no chat state. With a
    ``user_id`` the chat also reads that user's saved profile (match_my_cv, skill_gap_for).
    """
    profile = None
    if request.user_id:
        require_service_key(settings, x_service_key)
        profile = UserProfileTools(
            ProfileService(db, settings), request.user_id, lambda: _dense_search(settings)
        )
    try:
        result = chatbot.invoke(request.message, request.history, profile)
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Chat model failed ({type(error).__name__})",
        ) from error
    return ChatResponse(**result.model_dump())
