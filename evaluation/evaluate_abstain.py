"""Calibrate when search and CV match should answer "no matching job".

The platform only has IT jobs, so a query or a CV from another field still gets the
nearest IT jobs unless a threshold stops it. This script measures the scores the
thresholds would read:

- search: the LLM reranker's relevance (0..1) for every job of the 10 graded paraphrase
  pools (manual_grades_paraphrase.json: 2 relevant, 1 partly, 0 not), plus the top
  relevance for out-of-domain queries run through the full hybrid + rerank pipeline;
- cv: for synthetic CVs (abstain_cases.json, IT / non-IT / borderline), the number of
  taxonomy skills recognised in the CV and the best dense similarity among the jobs.

Paid calls: 10 reranker calls for the pools, 6 embedding + 6 reranker calls for the
out-of-domain queries, 10 CV extractions + 10 embeddings for the CVs. Dry run by default.

    python -m evaluation.evaluate_abstain          # plan only
    python -m evaluation.evaluate_abstain --run    # writes abstain_results.json
    python -m evaluation.evaluate_abstain --report # thresholds from the saved results
"""

import argparse
import json
from pathlib import Path
from statistics import median

from app.config import Settings

HERE = Path(__file__).parent
CASES_FILE = HERE / "abstain_cases.json"
POOLS_FILE = HERE / "rerank_pools.json"
GRADES_FILE = HERE / "manual_grades_paraphrase.json"
RESULTS_FILE = HERE / "abstain_results.json"
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def _hit(candidate: dict):
    from app.retrieval.types import SearchHit

    fields = SearchHit.__dataclass_fields__
    return SearchHit(**{key: value for key, value in candidate.items() if key in fields})


def _rerank(reranker, query: str, candidates: list, failures: list) -> list:
    """One retry on a malformed answer (duplicate or missing IDs), then record and skip."""
    for _ in range(2):
        try:
            return reranker.rerank(query, candidates)
        except Exception as error:  # noqa: BLE001 - a bad answer must not stop the run
            failure = type(error).__name__
    failures.append({"query": query, "error": failure})
    return []


def measure_search(settings: Settings) -> dict:
    from qdrant_client import QdrantClient  # noqa: F401  (import check before paid calls)

    from app.db.session import SessionLocal
    from app.retrieval.embeddings import build_embedding_provider
    from app.retrieval.factory import build_hybrid_search_service
    from app.retrieval.qdrant import build_qdrant_client
    from app.retrieval.reranker import LangChainJobReranker

    reranker = LangChainJobReranker(settings)
    grades = json.loads(GRADES_FILE.read_text(encoding="utf-8"))
    graded, failures = [], []
    for pool in json.loads(POOLS_FILE.read_text(encoding="utf-8")):
        ranked = _rerank(reranker, pool["query"], [_hit(c) for c in pool["candidates"]], failures)
        for hit in ranked:
            grade = grades.get(pool["id"], {}).get(str(hit.job_id))
            graded.append(
                {"pool": pool["id"], "job_id": hit.job_id, "relevance": hit.score, "grade": grade}
            )

    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    embedder = build_embedding_provider(settings)
    client = build_qdrant_client(settings.qdrant_url, settings.qdrant_timeout_seconds)
    off_domain = []
    with SessionLocal() as db:
        hybrid = build_hybrid_search_service(db, embedder, client, settings)
        for query in cases["off_domain_queries"]:
            candidates = hybrid.search(query, limit=settings.reranker_max_candidates)
            ranked = _rerank(reranker, query, candidates, failures)
            off_domain.append(
                {
                    "query": query,
                    "top": [
                        {"job_id": h.job_id, "title": h.title, "relevance": h.score}
                        for h in ranked[:3]
                    ],
                }
            )
    client.close()
    return {"graded_pool_jobs": graded, "off_domain": off_domain, "failures": failures}


def measure_cv(settings: Settings) -> list[dict]:
    from app.cv.extractor import LangChainCVExtractor
    from app.cv.gap import compute_job_gap, recognize_cv_skills
    from app.cv.match import build_cv_query
    from app.db.repositories import JobRepository
    from app.db.session import SessionLocal
    from app.retrieval.dense import DenseSearchService
    from app.retrieval.embeddings import build_embedding_provider
    from app.retrieval.qdrant import build_qdrant_client

    extractor = LangChainCVExtractor(settings)
    embedder = build_embedding_provider(settings)
    client = build_qdrant_client(settings.qdrant_url, settings.qdrant_timeout_seconds)
    dense = DenseSearchService(client, embedder, settings.qdrant_collection)
    weight = settings.cv_match_semantic_weight
    rows = []
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))["cvs"]
    with SessionLocal() as db:
        for case in cases:
            profile = extractor.extract(case["text"])
            recognized, unknown = recognize_cv_skills(db, profile, case["text"])
            hits = dense.search(
                build_cv_query(profile, recognized), limit=settings.cv_match_candidates
            )
            jobs = {job.id: job for job in JobRepository(db).get_many([h.job_id for h in hits])}
            scored = []
            for hit in hits:
                if hit.job_id in jobs:
                    gap = compute_job_gap(jobs[hit.job_id], set(recognized))
                    final = weight * hit.score + (1 - weight) * gap.fit_score
                    scored.append((final, hit.score, gap.fit_score, jobs[hit.job_id].title))
            scored.sort(reverse=True)
            best = scored[0] if scored else (0.0, 0.0, 0.0, None)
            rows.append(
                {
                    "id": case["id"],
                    "label": case["label"],
                    "recognized_skills": sorted(item.skill for item in recognized.values()),
                    "unrecognized_skills": sorted(unknown),
                    "top_semantic": round(max((h.score for h in hits), default=0.0), 4),
                    "best_final": round(best[0], 4),
                    "best_fit": round(best[2], 4),
                    "best_title": best[3],
                }
            )
    client.close()
    return rows


def report(results: dict) -> None:
    jobs = [row for row in results["search"]["graded_pool_jobs"] if row["grade"] is not None]
    print("Search: LLM reranker relevance by manual grade (graded pool jobs)")
    for grade in (2, 1, 0):
        values = sorted(row["relevance"] for row in jobs if row["grade"] == grade)
        if values:
            print(
                f"  grade {grade}: n={len(values)} min={values[0]:.2f} "
                f"median={median(values):.2f} max={values[-1]:.2f}"
            )
    print("  threshold | grade>=1 dropped | grade 0 dropped")
    relevant = [row for row in jobs if row["grade"] >= 1]
    irrelevant = [row for row in jobs if row["grade"] == 0]
    for threshold in THRESHOLDS:
        lost = sum(row["relevance"] < threshold for row in relevant)
        cut = sum(row["relevance"] < threshold for row in irrelevant)
        print(f"  {threshold:9.1f} | {lost:3d}/{len(relevant)} | {cut:3d}/{len(irrelevant)}")
    for failure in results["search"].get("failures", []):
        print(f"  reranker failed twice ({failure['error']}): {failure['query'][:50]}")
    print("Search: out-of-domain queries, top relevance")
    for row in results["search"]["off_domain"]:
        top = row["top"][0] if row["top"] else {}
        print(f"  {row['query'][:40]:40} {top.get('relevance', 0):.2f}  ({top.get('title')})")
    print("CV: recognised skills and scores")
    for row in results["cv"]:
        print(
            f"  {row['id']:20} {row['label']:10} skills={len(row['recognized_skills']):2d} "
            f"semantic={row['top_semantic']:.3f} final={row['best_final']:.3f} "
            f"fit={row['best_fit']:.2f} "
            f"| {row['best_title']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="Make the paid calls")
    parser.add_argument("--report", action="store_true", help="Report the saved results")
    args = parser.parse_args()
    if args.report:
        report(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    pools = len(json.loads(POOLS_FILE.read_text(encoding="utf-8")))
    queries, cvs = len(cases["off_domain_queries"]), len(cases["cvs"])
    print(
        f"Planned paid calls: {pools + queries} reranker, {cvs} CV extraction, "
        f"{queries + cvs} embedding"
    )
    if not args.run:
        print("Dry-run only; pass --run to measure.")
        return
    settings = Settings()
    results = {"search": measure_search(settings), "cv": measure_cv(settings)}
    RESULTS_FILE.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report(results)


if __name__ == "__main__":
    main()
