"""Every system prompt file loads and is safe inside a ChatPromptTemplate."""

import pytest
from langchain_core.prompts import ChatPromptTemplate

from app.prompts import PROMPTS_DIR, load_prompt

NAMES = sorted(path.name for path in PROMPTS_DIR.glob("*.md"))


def test_all_prompts_are_present() -> None:
    assert NAMES == [
        "chat_system.md",
        "cv_extract.md",
        "cv_ocr.md",
        "job_extract.md",
        "rerank.md",
        "router.md",
        "skill_learning.md",
        "sql_writer.md",
    ]


@pytest.mark.parametrize("name", NAMES)
def test_prompt_has_no_template_variables(name: str) -> None:
    text = load_prompt(name)
    assert text.strip() == text.strip("\n").strip() and text
    assert ChatPromptTemplate.from_messages([("system", text)]).input_variables == []


def test_missing_prompt_fails_loudly() -> None:
    with pytest.raises(FileNotFoundError):
        load_prompt("nope.md")
