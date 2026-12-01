from typing import Protocol

from langchain_core.prompts import ChatPromptTemplate

from app.config import Settings
from app.llm import (
    ChatModelConfigurationError,
    build_structured_chat_model,
    structured_output_guidance,
)
from app.prompts import load_prompt
from app.schemas.cv import CVExtraction


class CVExtractorError(RuntimeError):
    pass


class StructuredCVExtractor(Protocol):
    def extract(self, text: str) -> CVExtraction: ...


_SYSTEM_PROMPT = load_prompt("cv_extract.md")


class LangChainCVExtractor:
    def __init__(self, settings: Settings) -> None:
        try:
            selected = build_structured_chat_model(
                settings,
                CVExtraction,
                timeout_seconds=settings.cv_timeout_seconds,
                max_retries=0,
            )
        except ChatModelConfigurationError as error:
            raise CVExtractorError(str(error)) from error
        self._model = selected.runnable
        system_prompt = _SYSTEM_PROMPT
        system_prompt += structured_output_guidance(settings, CVExtraction)
        self._prompt = ChatPromptTemplate.from_messages(
            [("system", system_prompt), ("human", "<cv_data>\n{cv_text}\n</cv_data>")]
        )

    def extract(self, text: str) -> CVExtraction:
        try:
            result = self._model.invoke(self._prompt.invoke({"cv_text": text}))
            return CVExtraction.model_validate(result)
        except Exception as error:
            raise CVExtractorError("CV structured extraction failed") from error
