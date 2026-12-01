"""The chat layer's two own decisions, on chat_cases.json, with no LLM judge.

1. Which tool, if any: greetings, thanks, capability and off-topic messages call none;
   data questions call query_job_data; "jobs that fit me" calls match_my_cv and "what do
   I lack for job 12" skill_gap_for (cases with a saved-profile line).
2. Arguments: the query_job_data question must carry what the follow-up refers to
   ("còn ở HCM thì sao?" -> AI + Hồ Chí Minh), checked by keyword groups; profile tool
   arguments are checked against ``expect_args``.

The system prompt is built as in a real turn: a signed-in user, with the case's saved
profile line (``profile``) or "no saved profile yet".

Only the chatbot's first model step runs (CHAT_PROVIDER, Qwen by default), including
its retry when a reply states numbers before any lookup: one or two chat calls per case
and no agent (DeepSeek) calls. ``first_reply_*`` scores the reply before that retry.
Keywords are matched without accents.
"""

import json
import unicodedata
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.config import Settings
from app.graph.chatbot import SYSTEM_PROMPT, CareerChatbot, ChatTurn, history_messages
from evaluation.metrics import percentile

NO_PROFILE = "The user has no saved profile yet."

CASES_FILE = Path(__file__).with_name("chat_cases.json")
RESULTS_FILE = Path(__file__).with_name("chat_results.json")


def plain(text: str) -> str:
    """Lowercase without Vietnamese accents, so "Hồ Chí Minh" matches "ho chi minh"."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(char for char in text if unicodedata.category(char) != "Mn")


def rewrite_problems(question: str, case: dict) -> list[str]:
    """Keyword groups the rewritten question misses, and banned words it contains."""
    text = plain(question)
    problems = [
        "missing " + "|".join(group)
        for group in case.get("must_contain", [])
        if not any(plain(word) in text for word in group)
    ]
    problems += [
        f"contains {word}" for word in case.get("must_not_contain", []) if plain(word) in text
    ]
    return problems


def _calls(reply: BaseMessage | None) -> list[dict]:
    return list(getattr(reply, "tool_calls", None) or [])


def _tool_questions(reply: BaseMessage | None) -> list[str]:
    return [
        str(call.get("args", {}).get("question", ""))
        for call in _calls(reply)
        if call.get("name") == "query_job_data"
    ]


def expected_tools(case: dict) -> list[str | None]:
    """Acceptable first tool names; None stands for answering without a tool."""
    if "accept_tools" in case:
        return case["accept_tools"]
    return [case.get("expect_tool_name", "query_job_data" if case["expect_tool"] else None)]


def arg_problems(args: dict, case: dict) -> list[str]:
    """``expect_args``: a list of words means one of them (accent-insensitive), else equality."""
    problems = []
    for name, expected in case.get("expect_args", {}).items():
        value = args.get(name)
        if isinstance(expected, list) and all(isinstance(word, str) for word in expected):
            if not any(plain(word) in plain(str(value or "")) for word in expected):
                problems.append(f"{name}={value!r}")
        elif value != expected:
            problems.append(f"{name}={value!r}")
    return problems


def score_case(chatbot: CareerChatbot, case: dict) -> dict[str, object]:
    history = [ChatTurn.model_validate(turn) for turn in case.get("history", [])]
    earlier, _ = history_messages(history)
    system = SYSTEM_PROMPT + "\n\n" + case.get("profile", NO_PROFILE)
    messages = [SystemMessage(system), *earlier, HumanMessage(case["message"])]
    started = perf_counter()
    reply: BaseMessage | None = None
    received: list[BaseMessage] = []
    try:
        reply, received = chatbot.model_turn(messages)
        error = None
    except Exception as exc:  # report, do not stop the whole evaluation
        error = type(exc).__name__
    latency_ms = round((perf_counter() - started) * 1000)
    questions = _tool_questions(reply)
    calls = _calls(reply)
    called = calls[0]["name"] if calls else None
    accepted = expected_tools(case)
    tool_correct = error is None and called in accepted
    first_name = (
        (_calls(received[0])[0]["name"] if _calls(received[0]) else None) if received else None
    )
    if called == "query_job_data":
        problems = [p for question in questions for p in rewrite_problems(question, case)]
    elif called:
        problems = arg_problems(calls[0].get("args") or {}, case)
    else:
        problems = []
    if tool_correct and called:
        rewrite_correct: bool | None = not problems
    else:
        rewrite_correct = None  # no tool expected, or the wrong one (already a tool miss)
    return {
        "id": case["id"],
        "message": case["message"],
        "expect_tool": accepted,
        "called_tool": called,
        "tool_questions": questions,
        "tool_args": calls[0].get("args") if calls and called != "query_job_data" else None,
        "reply": None if calls or reply is None else reply.text[:300],
        "first_reply": None if first_name or not received else received[0].text[:300],
        "retried": len(received) > 1,
        "first_reply_tool_correct": error is None and first_name in accepted,
        "tool_correct": tool_correct,
        "rewrite_correct": rewrite_correct,
        "problems": problems,
        "latency_ms": latency_ms,
        "error": error,
    }


def score_chat(chatbot: CareerChatbot, cases: list[dict]) -> dict[str, object]:
    rows = [score_case(chatbot, case) for case in cases]
    rewrites = [row["rewrite_correct"] for row in rows if row["rewrite_correct"] is not None]
    latencies = [row["latency_ms"] for row in rows]
    return {
        "case_count": len(rows),
        "first_reply_tool_accuracy": mean(row["first_reply_tool_correct"] for row in rows),
        "tool_decision_accuracy": mean(row["tool_correct"] for row in rows),
        "retries": sum(row["retried"] for row in rows),
        "rewrite_accuracy": mean(rewrites) if rewrites else None,
        "rewrite_count": len(rewrites),
        "all_correct": mean(
            row["tool_correct"] and row["rewrite_correct"] is not False for row in rows
        ),
        "median_latency_ms": median(latencies),
        "p95_latency_ms": percentile(latencies, 0.95),
        "cases": rows,
    }


def evaluate() -> dict[str, object]:
    from app.graph.chatbot import build_chatbot

    settings = Settings()
    chatbot = build_chatbot(agent=None, settings=settings)  # the agent is never called
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    metrics = {"chat_provider": settings.chat_provider, **score_chat(chatbot, cases)}
    if settings.chat_provider == "bedrock":
        metrics["chat_model"] = settings.bedrock_model
    RESULTS_FILE.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, ensure_ascii=False))
