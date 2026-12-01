"""Faithfulness of the chat's final answers: does Qwen say only what its tools returned?

The chat eval stops at the first model step (which tool, which arguments). This one runs
whole turns and checks the reply against the evidence the chat model saw in that turn:
the same JSON ``evidence_json`` / ``profile_evidence_json`` built for it. An LLM judge
(DeepSeek, no Bedrock fallback, so Qwen never grades Qwen) splits the reply into claims and
labels each supported / contradicted / not_found, quoting the evidence. It checks the
answer against the evidence only; whether search found the right jobs is retrieval's job.

Two paid steps, each saved, so a rerun never pays twice for the same thing:
  --collect    run every case in faithfulness_cases.json through the real chat (Qwen,
               the DeepSeek agent, embeddings) -> faithfulness_runs.json
  --judge      one judge call per answer that used a tool -> faithfulness_results.json
  --report     recompute the metrics from faithfulness_results.json (free)
  --agreement  judge vs your own labels: fill "human_label" on claims in
               faithfulness_results.json, then run this (free)
Without a flag it prints the plan and exits. Profile cases use a temporary user
("faithfulness-eval") created through update_profile and deleted afterwards.
"""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

HERE = Path(__file__).parent
CASES_FILE = HERE / "faithfulness_cases.json"
RUNS_FILE = HERE / "faithfulness_runs.json"
RESULTS_FILE = HERE / "faithfulness_results.json"
JUDGE_PROMPT_FILE = HERE / "faithfulness_judge.md"
EVAL_USER = "faithfulness-eval"
EVAL_PROFILE = {
    "add_skills": ["Python", "FastAPI", "Docker", "PostgreSQL", "SQL"],
    "desired_roles": ["Backend Developer"],
    "locations": ["Hồ Chí Minh"],
    "years_experience": 1,
}
LABELS = ("supported", "contradicted", "not_found")


class Claim(BaseModel):
    claim: str = Field(description="One atomic factual claim from the answer")
    label: Literal["supported", "contradicted", "not_found"]
    evidence_quote: str = Field(default="", description="Exact text from the evidence")


class Verdict(BaseModel):
    claims: list[Claim] = Field(default_factory=list)


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return " ".join(text.replace('"', " ").split())


def quote_found(quote: str, evidence: list[str]) -> bool:
    """A supported claim's quote must really be in the evidence (accent/space-insensitive).

    The judge may join several fragments with "..."; each fragment must be there."""
    fragments = [_plain(part).strip(" ,") for part in re.split(r"\.\.\.|…", quote)]
    fragments = [part for part in fragments if part]
    text = " ".join(_plain(item) for item in evidence)
    return bool(fragments) and all(part in text for part in fragments)


def score(results: list[dict]) -> dict:
    """Claim- and answer-level faithfulness over judged answers."""
    judged = [row for row in results if row.get("claims") is not None]
    claims = [claim for row in judged for claim in row["claims"]]
    labels = Counter(claim["label"] for claim in claims)
    supported = [claim for claim in claims if claim["label"] == "supported"]
    unquoted = [claim for claim in supported if not claim.get("quote_found")]
    faithful = [row for row in judged if all(c["label"] == "supported" for c in row["claims"])]
    return {
        "answers": len(results),
        "answers_judged": len(judged),
        "answers_without_tools": sum(row.get("skipped") == "no tool ran" for row in results),
        "claims": len(claims),
        "labels": {label: labels.get(label, 0) for label in LABELS},
        "claim_support_rate": round(len(supported) / len(claims), 3) if claims else None,
        "faithful_answer_rate": round(len(faithful) / len(judged), 3) if judged else None,
        # Supported claims whose quote is not in the evidence: the judge may be lenient.
        "supported_without_quote": len(unquoted),
        "unfaithful_claims": [
            {"id": row["id"], "claim": claim["claim"], "label": claim["label"]}
            for row in judged
            for claim in row["claims"]
            if claim["label"] != "supported"
        ],
    }


def agreement(results: list[dict]) -> dict:
    """Judge label vs your ``human_label`` on the claims you labelled; Cohen's kappa."""
    pairs = [
        (claim["label"], claim["human_label"])
        for row in results
        for claim in row.get("claims") or []
        if claim.get("human_label") in LABELS
    ]
    if not pairs:
        return {"labelled": 0}
    agree = sum(judge == human for judge, human in pairs) / len(pairs)
    judge_counts = Counter(judge for judge, _ in pairs)
    human_counts = Counter(human for _, human in pairs)
    chance = sum(judge_counts[x] * human_counts[x] for x in LABELS) / len(pairs) ** 2
    kappa = (agree - chance) / (1 - chance) if chance < 1 else 1.0
    return {
        "labelled": len(pairs),
        "agreement": round(agree, 3),
        "cohen_kappa": round(kappa, 3),
        "disagreements": [
            {"judge": judge, "human": human} for judge, human in pairs if judge != human
        ],
    }


# ------------------------------------------------------------------ paid steps


def collect() -> list[dict]:
    from app.config import Settings
    from app.db.session import get_db
    from app.graph.chatbot import (
        ChatTurn,
        build_chatbot,
        evidence_json,
        profile_evidence_json,
    )
    from app.graph.factory import build_career_agent
    from app.graph.router import build_question_router
    from app.profiles.service import ProfileService
    from app.profiles.tools import UserProfileTools
    from app.retrieval.dense import DenseSearchService
    from app.retrieval.embeddings import build_embedding_provider
    from app.retrieval.qdrant import build_qdrant_client
    from app.tracing import flush_tracing

    settings = Settings()
    db = next(get_db())
    chatbot = build_chatbot(
        build_career_agent(db, settings, build_question_router(settings)), settings
    )
    service = ProfileService(db, settings)

    def dense():
        client = build_qdrant_client(settings.qdrant_url, settings.qdrant_timeout_seconds)
        return DenseSearchService(
            client, build_embedding_provider(settings), settings.qdrant_collection
        )

    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    runs = []
    service.delete(EVAL_USER)
    service.update(EVAL_USER, **EVAL_PROFILE)
    try:
        for case in cases:
            profile = UserProfileTools(service, EVAL_USER, dense) if case.get("profile") else None
            history = [ChatTurn.model_validate(turn) for turn in case.get("history", [])]
            try:
                result = chatbot.invoke(case["message"], history, profile)
            except Exception as error:  # record it, keep going
                runs.append({"id": case["id"], "message": case["message"], "error": repr(error)})
                print(f"{case['id']}: error {type(error).__name__}")
                continue
            evidence = [evidence_json(run) for run in result.tool_runs] + [
                profile_evidence_json(run) for run in result.profile_runs
            ]
            runs.append(
                {
                    "id": case["id"],
                    "message": case["message"],
                    "answer": result.answer,
                    "evidence": evidence,
                    "warnings": result.warnings,
                    "llm_calls": result.llm_calls,
                }
            )
            print(f"{case['id']}: {len(evidence)} tool result(s), {result.llm_calls} chat calls")
    finally:
        service.delete(EVAL_USER)
        flush_tracing(settings)
    RUNS_FILE.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return runs


def judge(runs: list[dict]) -> list[dict]:
    from langchain_core.prompts import ChatPromptTemplate

    from app.config import Settings
    from app.llm import build_structured_chat_model, structured_output_guidance

    settings = Settings()
    model = build_structured_chat_model(
        settings,
        Verdict,
        timeout_seconds=max(settings.agent_timeout_seconds, 60),
        max_retries=1,
        fallback=False,  # DeepSeek only: Qwen wrote the answers
    ).runnable
    system = JUDGE_PROMPT_FILE.read_text(encoding="utf-8").replace("{", "{{").replace("}", "}}")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system + structured_output_guidance(settings, Verdict)),
            (
                "human",
                "User question:\n<question>{question}</question>\n\n"
                "Evidence (tool results the chatbot saw):\n<evidence>{evidence}</evidence>\n\n"
                "Chatbot answer:\n<answer>{answer}</answer>",
            ),
        ]
    )
    results = []
    for run in runs:
        row = {key: run.get(key) for key in ("id", "message", "answer", "evidence")}
        if run.get("error"):
            results.append({**row, "skipped": "chat error", "claims": None})
            continue
        if not run["evidence"]:
            results.append({**row, "skipped": "no tool ran", "claims": None})
            continue
        messages = prompt.invoke(
            {
                "question": run["message"],
                "evidence": "\n".join(run["evidence"]),
                "answer": run["answer"],
            }
        )
        verdict, error = None, None
        for _ in range(2):  # the model now and then returns a malformed object
            try:
                verdict = Verdict.model_validate(model.invoke(messages))
                break
            except Exception as exc:
                error = exc
        if verdict is None:
            results.append(
                {**row, "skipped": f"judge error {type(error).__name__}", "claims": None}
            )
            continue
        claims = [
            {
                **claim.model_dump(),
                "quote_found": claim.label != "supported"
                or quote_found(claim.evidence_quote, run["evidence"]),
                "human_label": None,
            }
            for claim in verdict.claims
        ]
        results.append({**row, "claims": claims})
        bad = sum(claim["label"] != "supported" for claim in claims)
        print(f"{run['id']}: {len(claims)} claims, {bad} not supported")
    return results


def _write_results(results: list[dict]) -> dict:
    metrics = score(results)
    payload = {"metrics": metrics, "answers": results}
    RESULTS_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    for flag in ("--collect", "--judge", "--report", "--agreement"):
        group.add_argument(flag, action="store_true")
    args = parser.parse_args()
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    if args.collect:
        collect()
        print(f"Saved {RUNS_FILE.name}; next: --judge")
    elif args.judge:
        results = judge(json.loads(RUNS_FILE.read_text(encoding="utf-8")))
        print(json.dumps(_write_results(results), indent=2, ensure_ascii=False))
    elif args.report or args.agreement:
        results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))["answers"]
        report = agreement(results) if args.agreement else _write_results(results)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(
            f"{len(cases)} cases. --collect runs each through the real chat (about 2-4 chat "
            "calls and 1-3 agent calls per case); --judge adds one DeepSeek call per answer "
            "that used a tool."
        )


if __name__ == "__main__":
    main()
