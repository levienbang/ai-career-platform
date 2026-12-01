"""Dropping jobs the LLM reranker scored as unrelated."""

from app.tools.search_tool import SearchToolJob, SearchToolResult, drop_low_relevance


def _result(reranker, *scores):
    jobs = [
        SearchToolJob(
            job_id=index,
            score=score,
            title="t",
            company=None,
            location=None,
            employment_type=None,
            experience_years_min=None,
            required_skills=[],
            preferred_skills=[],
            evidence="",
        )
        for index, score in enumerate(scores, 1)
    ]
    return SearchToolResult(query="q", jobs=jobs, reranker=reranker)


def test_llm_scores_under_the_threshold_are_dropped() -> None:
    result = drop_low_relevance(_result("llm", 0.9, 0.31, 0.12), 0.3)

    assert [job.job_id for job in result.jobs] == [1, 2]
    assert result.low_relevance_dropped == 1


def test_an_unrelated_query_can_end_with_no_jobs() -> None:
    result = drop_low_relevance(_result("llm", 0.12, 0.05), 0.3)

    assert result.jobs == [] and result.low_relevance_dropped == 2


def test_other_rerankers_and_a_zero_threshold_pass_through() -> None:
    for reranker in ("cross_encoder", "none"):
        assert len(drop_low_relevance(_result(reranker, -3.0, 0.01), 0.3).jobs) == 2
    assert len(drop_low_relevance(_result("llm", 0.01), 0).jobs) == 1
