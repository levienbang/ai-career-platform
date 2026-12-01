"""Conversational layer over the existing career agent.

A chat model (DeepSeek, Qwen on Bedrock as the backup) reads the conversation and either
answers directly (greetings, what the assistant can do) or calls one tool,
``query_job_data``, which runs the existing LangGraph agent (router -> SQL / search) on
a standalone question. The model then writes the reply from that tool result only.

Guards against made-up answers:
- Tool results live only inside the current turn. Earlier turns keep only their text,
  so a follow-up question has to call the tool again instead of trusting memory.
- At most ``MAX_TOOL_CALLS`` tool calls per turn; after that the model must answer.
- Every job ID the reply mentions must be in this turn's tool results; any other ID is
  reported in ``warnings``.
- A reply that states numbers before any tool ran this turn is sent back once with a
  reminder to call the tool; if the model still answers without it, a warning says so.
- If the chat model fails after a tool ran, the agent's template answer is returned.
"""

import json
import re
from time import perf_counter
from typing import Any, Literal, Protocol, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.graph.builder import AgentRunResult
from app.prompts import load_prompt
from app.schemas.profile import ProfileToolRun

MAX_TOOL_CALLS = 3
CONTEXT_TOKENS = 100_000  # default budget for one chat model call (settings override)
TURN_CHARS = 8_000  # one earlier turn, after trimming
# Room kept free in the budget for the system prompt, tool results and the reply.
RESERVED_TOKENS = 12_000
CHARS_PER_TOKEN = 3  # rough for Vietnamese and English; used only to trim history
EVIDENCE_ROWS = 20
EVIDENCE_SKILLS = 8
JOB_ID_PATTERN = re.compile(r"\b(?:job|id)\s*[#:_-]?\s*(\d+)\b", re.IGNORECASE)
DIGIT_PATTERN = re.compile(r"\d")
LOOKUP_REMINDER = (
    "Check: your reply states numbers, but no tool ran in this turn. Numbers and job "
    "facts must come from query_job_data. Call the tool now with a standalone question."
)
UNCHECKED_WARNING = "Câu trả lời có số liệu nhưng không tra dữ liệu ở lượt này."
REMOVED_RESULT = "Result from an earlier turn, removed. Call the tool again for current data."
PROFILE_TOOLS = ("match_my_cv", "skill_gap_for", "update_profile")
NO_USER = "No signed-in user: profile tools are unavailable in this chat."
PROFILE_FALLBACK = "Kết quả theo hồ sơ của bạn ở bên dưới."
CONTEXT_TOOL = "context_usage"

SYSTEM_PROMPT = load_prompt("chat_system.md")


class JobDataQuery(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=500,
        description="One standalone question about jobs, skills, companies or statistics",
    )


class ProfileMatchQuery(BaseModel):
    location: str | None = Field(
        default=None, max_length=100, description="City to filter on, as the user said it"
    )
    since_days: int | None = Field(
        default=None, ge=1, le=90, description="Only jobs added in the last N days (today: 1)"
    )
    limit: int = Field(default=5, ge=1, le=10)


class SkillGapQuery(BaseModel):
    job_ids: list[int] = Field(min_length=1, max_length=5, description="Job IDs to compare")


class ProfileUpdate(BaseModel):
    """Only what the user said about themselves in this message; omitted fields stay."""

    add_skills: list[str] = Field(
        default_factory=list, max_length=10, description="Skills the user says they have"
    )
    remove_skills: list[str] = Field(
        default_factory=list, max_length=10, description="Skills the user says to drop"
    )
    desired_roles: list[str] | None = Field(
        default=None, max_length=5, description="Roles the user now wants (replaces the list)"
    )
    locations: list[str] | None = Field(
        default=None, max_length=5, description="Cities the user now wants (replaces the list)"
    )
    years_experience: int | None = Field(default=None, ge=0, le=50)


class CareerAgentLike(Protocol):
    def invoke(self, question: str) -> AgentRunResult: ...


class ProfileToolsLike(Protocol):
    """The signed-in user's saved profile, for the chat's profile tools."""

    def brief(self) -> str | None: ...

    def match(
        self, *, location: str | None, since_days: int | None, limit: int
    ) -> ProfileToolRun: ...

    def gaps(self, job_ids: list[int]) -> ProfileToolRun: ...

    def update(self, **changes: Any) -> ProfileToolRun: ...


class ToolCallRecord(BaseModel):
    """A profile tool call an earlier assistant turn made; replayed without its result."""

    name: Literal["match_my_cv", "skill_gap_for", "update_profile"]
    args: dict = Field(default_factory=dict)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=TURN_CHARS)
    # Questions this (assistant) turn sent to query_job_data; replayed as tool calls.
    lookups: list[str] = Field(default_factory=list, max_length=MAX_TOOL_CALLS)
    calls: list[ToolCallRecord] = Field(default_factory=list, max_length=MAX_TOOL_CALLS)


class ChatRunResult(BaseModel):
    answer: str
    tool_runs: list[AgentRunResult] = Field(default_factory=list)
    profile_runs: list[ProfileToolRun] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    # Context size of the last chat model call (prompt tokens the provider reported),
    # the budget it is held to, and every chat token this turn spent (prompt + reply).
    context_tokens: int = 0
    context_limit: int = CONTEXT_TOKENS
    tokens_used: int = 0
    history_dropped: int = 0
    latency_ms: float = Field(ge=0)


class ChatState(TypedDict, total=False):
    messages: list[BaseMessage]
    tool_runs: list[AgentRunResult]
    profile_runs: list[ProfileToolRun]
    tool_calls: int
    llm_calls: int
    context_tokens: int
    tokens_used: int
    unchecked_numbers: bool
    history_kept: int
    history_dropped: int


def job_data_tool() -> StructuredTool:
    """Schema-only tool: the graph runs it, so the function body is never called."""

    def query_job_data(question: str) -> str:
        raise RuntimeError("query_job_data is executed by the chat graph")

    return StructuredTool.from_function(
        query_job_data,
        name="query_job_data",
        description=(
            "Search and count jobs on the platform. Handles semantic job search, SQL "
            "statistics (counts, top skills, by location or company) or both."
        ),
        args_schema=JobDataQuery,
    )


def _schema_tool(name: str, description: str, schema: type[BaseModel]) -> StructuredTool:
    def run(**_: Any) -> str:
        raise RuntimeError(f"{name} is executed by the chat graph")

    return StructuredTool.from_function(run, name=name, description=description, args_schema=schema)


def profile_tools() -> list[StructuredTool]:
    """Schema-only tools over the signed-in user's saved profile (from an uploaded CV)."""
    return [
        _schema_tool(
            "match_my_cv",
            "Jobs that fit the user's saved profile, best first, with matched and missing "
            "skills. Optional filters: a city, and only jobs added in the last N days.",
            ProfileMatchQuery,
        ),
        _schema_tool(
            "skill_gap_for",
            "Skills the user's saved profile has and lacks for the given job IDs.",
            SkillGapQuery,
        ),
        _schema_tool(
            "update_profile",
            "Save what the user states about themselves (skills they have or dropped, "
            "roles or cities they want, years of experience) to their profile. Not for "
            "questions about jobs or skills.",
            ProfileUpdate,
        ),
    ]


class NoArguments(BaseModel):
    pass


def context_tool() -> StructuredTool:
    return _schema_tool(
        CONTEXT_TOOL,
        "How full this conversation's context window is: tokens of the last model call "
        "against the budget, earlier messages kept or dropped to fit, tokens spent this "
        "turn. Only when the user asks about the context, memory or token use.",
        NoArguments,
    )


def context_usage_json(state: "ChatState", limit: int) -> str:
    """Measured, not estimated: the provider's prompt-token count of the last model call."""
    used = state.get("context_tokens", 0)
    return json.dumps(
        {
            "tool": CONTEXT_TOOL,
            "context_tokens": used,
            "context_limit": limit,
            "context_percent": round(100 * used / limit, 1) if limit else None,
            "earlier_messages_kept": state.get("history_kept", 0),
            "earlier_messages_dropped": state.get("history_dropped", 0),
            "tokens_spent_this_turn": state.get("tokens_used", 0),
            "note": "context_tokens covers the system prompt, tool definitions, the kept "
            "history and this message; the oldest messages are dropped past the limit.",
        }
    )


def profile_evidence_json(run: ProfileToolRun) -> str:
    evidence: dict[str, Any] = {"tool": run.tool}
    if run.notice:
        evidence["notice"] = run.notice
    if run.changes:
        evidence["changes"] = run.changes
    if run.matches:
        evidence["top_matches"] = [
            {
                "job_id": job.job_id,
                "title": job.title,
                "company": job.company,
                "location": job.location,
                "fit": round(job.final_score, 2),
                "matched_skills": job.matched_skills[:EVIDENCE_SKILLS],
                "missing_required_skills": job.missing_required_skills[:EVIDENCE_SKILLS],
            }
            for job in run.matches
        ]
    if run.gaps:
        evidence["gaps"] = [
            {
                "job_id": gap.job_id,
                "title": gap.title,
                "matched_skills": gap.matched_skills,
                "missing_required_skills": gap.missing_required_skills,
                "missing_preferred_skills": gap.missing_preferred_skills,
            }
            for gap in run.gaps
        ]
    return json.dumps(evidence, ensure_ascii=False, default=str)


def evidence_json(run: AgentRunResult) -> str:
    """Compact tool result for the chat model: rows and job facts, no long documents."""
    evidence: dict[str, Any] = {"route": run.route}
    if run.sql_result is not None:
        evidence["sql"] = {
            "columns": run.sql_result.columns,
            "rows": run.sql_result.rows[:EVIDENCE_ROWS],
            "row_count": run.sql_result.row_count,
        }
    if run.search_result is not None:
        if dropped := run.search_result.low_relevance_dropped:
            evidence["low_relevance_dropped"] = dropped
        evidence["top_matches"] = [
            {
                "job_id": job.job_id,
                "title": job.title,
                "company": job.company,
                "location": job.location,
                "employment_type": job.employment_type,
                "experience_years_min": job.experience_years_min,
                "required_skills": job.required_skills[:EVIDENCE_SKILLS],
                "preferred_skills": job.preferred_skills[:EVIDENCE_SKILLS],
            }
            for job in run.search_result.jobs
        ]
    if run.errors:
        evidence["errors"] = run.errors
    return json.dumps(evidence, ensure_ascii=False, default=str)


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 4


def turn_messages(turn: ChatTurn, index: int) -> list[BaseMessage]:
    """One earlier turn; an assistant turn's lookups become tool calls without results."""
    content = turn.content[:TURN_CHARS]
    if turn.role == "user":
        return [HumanMessage(content)]
    calls = [
        {"name": "query_job_data", "args": {"question": question[:500]}}
        for question in turn.lookups
    ] + [{"name": call.name, "args": call.args} for call in turn.calls]
    if not calls:
        return [AIMessage(content)]
    calls = [{**call, "id": f"h{index}_{n}"} for n, call in enumerate(calls)]
    removed = [ToolMessage(REMOVED_RESULT, tool_call_id=call["id"]) for call in calls]
    return [AIMessage(content="", tool_calls=calls), *removed, AIMessage(content)]


def history_messages(
    history: list[ChatTurn], budget_tokens: int = CONTEXT_TOKENS - RESERVED_TOKENS
) -> tuple[list[BaseMessage], int]:
    """Newest turns that fit ``budget_tokens``; returns (messages, dropped turns).

    Tool results from earlier turns are never carried over, only what was said and
    which questions were looked up.
    """
    kept: list[list[BaseMessage]] = []
    used = 0
    for index in range(len(history) - 1, -1, -1):
        turn = history[index]
        messages = turn_messages(turn, index)
        cost = sum(estimate_tokens(str(m.content)) for m in messages)
        replayed = [*turn.lookups, *(json.dumps(call.args) for call in turn.calls)]
        cost += sum(
            estimate_tokens(text) + len(REMOVED_RESULT) // CHARS_PER_TOKEN for text in replayed
        )
        if used + cost > budget_tokens:
            break
        used += cost
        kept.append(messages)
    kept.reverse()
    return [m for messages in kept for m in messages], len(history) - len(kept)


def _usage(message: BaseMessage) -> tuple[int, int]:
    usage = getattr(message, "usage_metadata", None) or {}
    return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)


def ungrounded_job_ids(
    answer: str, runs: list[AgentRunResult], profile_runs: list[ProfileToolRun] = ()
) -> list[int]:
    known = {job.job_id for run in runs if run.search_result for job in run.search_result.jobs}
    for run in profile_runs:
        known.update(job.job_id for job in run.matches)
        known.update(gap.job_id for gap in run.gaps)
        known.update(int(job_id) for job_id in run.args.get("job_ids") or [])
    for run in runs:
        if run.sql_result is None:
            continue
        for row in run.sql_result.rows:
            known.update(value for value in row if isinstance(value, int))
    mentioned = [int(value) for value in JOB_ID_PATTERN.findall(answer)]
    return sorted({job_id for job_id in mentioned if job_id not in known})


def _text(message: BaseMessage) -> str:
    return message.text.strip() if isinstance(message.text, str) else ""


def states_unchecked_numbers(reply: BaseMessage, tool_calls_done: int) -> bool:
    """A final reply with digits although no tool ran this turn: likely made-up data."""
    return (
        tool_calls_done == 0
        and not getattr(reply, "tool_calls", None)
        and bool(DIGIT_PATTERN.search(_text(reply)))
    )


class CareerChatbot:
    def __init__(
        self,
        agent: CareerAgentLike,
        model: Runnable,
        answer_model: Runnable,
        *,
        max_tool_calls: int = MAX_TOOL_CALLS,
        context_tokens: int = CONTEXT_TOKENS,
        callbacks: list | None = None,
    ) -> None:
        """``model`` has the tool bound; ``answer_model`` has none (used once the cap is hit)."""
        self.agent = agent
        self.model = model
        self.answer_model = answer_model
        self.max_tool_calls = max_tool_calls
        self.context_tokens = context_tokens
        self.callbacks = callbacks or []
        self._profile: ProfileToolsLike | None = None
        self.graph = self._build_graph()

    def model_turn(
        self, messages: list[BaseMessage], tool_calls_done: int = 0
    ) -> tuple[BaseMessage, list[BaseMessage]]:
        """One model step: (reply to keep, every reply received, for usage counting).

        A reply with numbers before any lookup is retried once with LOOKUP_REMINDER.
        """
        if tool_calls_done >= self.max_tool_calls:
            reply = self.answer_model.invoke(messages)
            return reply, [reply]
        reply = self.model.invoke(messages)
        if not states_unchecked_numbers(reply, tool_calls_done):
            return reply, [reply]
        retry = self.model.invoke([*messages, reply, HumanMessage(LOOKUP_REMINDER)])
        return retry, [reply, retry]

    def _job_data(self, args: dict, runs: list[AgentRunResult]) -> str:
        question = str(args.get("question", "")).strip()[:500]
        if not question:
            return "The tool needs a non-empty question."
        run = self.agent.invoke(question)
        runs.append(run)
        return evidence_json(run)

    def _profile_tool(self, name: str, args: dict) -> ProfileToolRun | str:
        """Run a profile tool; a string is an error message for the model."""
        tools = self._profile
        if tools is None:
            return NO_USER
        if name == "match_my_cv":
            query = ProfileMatchQuery.model_validate(args)
            return tools.match(
                location=query.location, since_days=query.since_days, limit=query.limit
            )
        if name == "update_profile":
            return tools.update(**ProfileUpdate.model_validate(args).model_dump())
        return tools.gaps(SkillGapQuery.model_validate(args).job_ids)

    def _build_graph(self):
        def call_model(state: ChatState) -> ChatState:
            reply, received = self.model_turn(state["messages"], state["tool_calls"])
            prompt_tokens = state["context_tokens"]
            tokens_used = state["tokens_used"]
            for message in received:
                sent, replied = _usage(message)
                prompt_tokens = sent or prompt_tokens
                tokens_used += sent + replied
            return {
                "messages": [*state["messages"], reply],
                "llm_calls": state["llm_calls"] + len(received),
                "context_tokens": prompt_tokens,
                "tokens_used": tokens_used,
                "unchecked_numbers": states_unchecked_numbers(reply, state["tool_calls"]),
            }

        def run_tools(state: ChatState) -> ChatState:
            reply = state["messages"][-1]
            messages = list(state["messages"])
            runs = list(state["tool_runs"])
            profile_runs = list(state["profile_runs"])
            used = state["tool_calls"]
            for call in reply.tool_calls:
                if used >= self.max_tool_calls:
                    content = "Tool call limit reached; answer from the results above."
                else:
                    used += 1
                    try:
                        if call["name"] == CONTEXT_TOOL:
                            content = context_usage_json(state, self.context_tokens)
                        elif call["name"] in PROFILE_TOOLS:
                            run = self._profile_tool(call["name"], call.get("args") or {})
                            if isinstance(run, str):
                                content = run
                            else:
                                profile_runs.append(run)
                                content = profile_evidence_json(run)
                        else:
                            content = self._job_data(call.get("args") or {}, runs)
                    except Exception as error:  # tell the model, do not end the chat
                        content = f"The tool failed ({type(error).__name__}); no data."
                messages.append(ToolMessage(content=content, tool_call_id=call["id"]))
            return {
                "messages": messages,
                "tool_runs": runs,
                "profile_runs": profile_runs,
                "tool_calls": used,
            }

        def after_model(state: ChatState) -> Literal["tools", "__end__"]:
            reply = state["messages"][-1]
            return "tools" if getattr(reply, "tool_calls", None) else END

        graph = StateGraph(ChatState)
        graph.add_node("model", call_model)
        graph.add_node("tools", run_tools)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", after_model)
        graph.add_edge("tools", "model")
        return graph.compile()

    def invoke(
        self,
        message: str,
        history: list[ChatTurn] | None = None,
        profile: ProfileToolsLike | None = None,
    ) -> ChatRunResult:
        """One turn. ``profile`` gives the signed-in user's saved profile to the tools; its
        one-line brief joins the system prompt. A chatbot serves one request at a time."""
        started = perf_counter()
        self._profile = profile
        system = SYSTEM_PROMPT
        if profile is None:
            system += "\n\n" + NO_USER
        else:
            system += "\n\n" + (profile.brief() or "The user has no saved profile yet.")
        budget = max(self.context_tokens - RESERVED_TOKENS - estimate_tokens(message + system), 0)
        earlier, dropped = history_messages(history or [], budget)
        state: ChatState = {
            "messages": [SystemMessage(system), *earlier, HumanMessage(message)],
            "tool_runs": [],
            "profile_runs": [],
            "tool_calls": 0,
            "llm_calls": 0,
            "context_tokens": 0,
            "tokens_used": 0,
            "unchecked_numbers": False,
            "history_kept": len(history or []) - dropped,
            "history_dropped": dropped,
        }
        warnings: list[str] = []
        try:
            # Stream the state after every step, so tool results survive a later failure.
            # Each tool round is two graph steps; the cap keeps the loop bounded.
            steps = self.graph.stream(
                dict(state),
                config={
                    "recursion_limit": 4 + 2 * self.max_tool_calls,
                    "callbacks": self.callbacks,
                    "run_name": "chat_turn",
                },
                stream_mode="values",
            )
            for step in steps:
                state = step
            answer = _text(state["messages"][-1])
        except Exception:
            runs = state.get("tool_runs") or []
            if not runs and not state.get("profile_runs"):
                raise
            # The chat model failed after the data came back: show the tools' own results.
            answer = runs[-1].answer if runs else PROFILE_FALLBACK
            warnings.append("Mô hình chat lỗi; hiển thị kết quả tra cứu gốc.")
        runs = state.get("tool_runs") or []
        profile_runs = state.get("profile_runs") or []
        if not answer:
            if runs:
                answer = runs[-1].answer
            else:
                answer = PROFILE_FALLBACK if profile_runs else "Xin lỗi, mình chưa trả lời được."
        if state.get("unchecked_numbers"):
            warnings.append(UNCHECKED_WARNING)
        if unknown := ungrounded_job_ids(answer, runs, profile_runs):
            warnings.append(
                "Câu trả lời nhắc job không có trong dữ liệu tra được: "
                + ", ".join(str(job_id) for job_id in unknown)
            )
        return ChatRunResult(
            answer=answer,
            tool_runs=runs,
            profile_runs=profile_runs,
            warnings=warnings,
            llm_calls=state.get("llm_calls", 0),
            context_tokens=state.get("context_tokens", 0),
            context_limit=self.context_tokens,
            tokens_used=state.get("tokens_used", 0),
            history_dropped=dropped,
            latency_ms=(perf_counter() - started) * 1000,
        )


def build_chatbot(agent: CareerAgentLike, settings) -> CareerChatbot:
    from app.llm import build_tool_chat_model
    from app.tracing import build_agent_callbacks

    options = {
        "timeout_seconds": settings.agent_timeout_seconds,
        "max_retries": settings.agent_max_retries,
    }
    return CareerChatbot(
        agent,
        build_tool_chat_model(
            settings, [job_data_tool(), *profile_tools(), context_tool()], **options
        ),
        build_tool_chat_model(settings, [], **options),
        context_tokens=settings.chat_context_tokens,
        callbacks=build_agent_callbacks(settings),
    )
