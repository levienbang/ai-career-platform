from typing import Protocol

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from app.config import Settings
from app.graph.state import AgentRoute, SQLScope
from app.llm import (
    ChatModelConfigurationError,
    build_structured_chat_model,
    structured_output_guidance,
)
from app.prompts import load_prompt


class AgentRouterConfigurationError(RuntimeError):
    pass


class AgentRoutingError(RuntimeError):
    pass


class RouteDecision(BaseModel):
    route: AgentRoute
    sql_scope: SQLScope


class QuestionRouter(Protocol):
    def decide(self, question: str) -> RouteDecision: ...


class LangChainQuestionRouter:
    def __init__(self, settings: Settings) -> None:
        try:
            selected = build_structured_chat_model(
                settings,
                RouteDecision,
                timeout_seconds=settings.agent_timeout_seconds,
                max_retries=settings.agent_max_retries,
            )
        except ChatModelConfigurationError as error:
            raise AgentRouterConfigurationError(str(error)) from error
        self._model = selected.runnable
        output_guidance = structured_output_guidance(settings, RouteDecision)
        self._prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    load_prompt("router.md") + output_guidance,
                ),
                ("human", "<question>{question}</question>"),
            ]
        )

    def decide(self, question: str) -> RouteDecision:
        try:
            messages = self._prompt.invoke({"question": question})
            return RouteDecision.model_validate(self._model.invoke(messages))
        except Exception as error:
            raise AgentRoutingError("Question routing failed") from error


def build_question_router(settings: Settings) -> QuestionRouter:
    return LangChainQuestionRouter(settings)
