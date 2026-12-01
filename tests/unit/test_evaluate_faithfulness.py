from evaluation.evaluate_faithfulness import agreement, quote_found, score

EVIDENCE = [
    '{"route": "search", "jobs": [{"job_id": 12, "title": "Python Developer", '
    '"location": "hồ chí minh", "experience_years_min": 0}]}'
]


def _claim(label, quote="", found=True, human=None):
    return {
        "claim": "c",
        "label": label,
        "evidence_quote": quote,
        "quote_found": found,
        "human_label": human,
    }


def test_quotes_are_matched_without_accents_quotes_or_spacing() -> None:
    assert quote_found('"title": "Python Developer"', EVIDENCE)
    assert quote_found("Ho Chi Minh", EVIDENCE)
    assert not quote_found("Django", EVIDENCE)
    assert not quote_found("", EVIDENCE)


def test_score_counts_claims_answers_and_unquoted_support() -> None:
    results = [
        {"id": "a", "claims": [_claim("supported", "x"), _claim("supported", "y")]},
        {"id": "b", "claims": [_claim("supported", "x", found=False), _claim("not_found")]},
        {"id": "c", "claims": None, "skipped": "no tool ran"},
    ]

    metrics = score(results)

    assert metrics["answers_judged"] == 2 and metrics["answers_without_tools"] == 1
    assert metrics["labels"] == {"supported": 3, "contradicted": 0, "not_found": 1}
    assert metrics["claim_support_rate"] == 0.75
    assert metrics["faithful_answer_rate"] == 0.5
    assert metrics["supported_without_quote"] == 1
    assert metrics["unfaithful_claims"] == [{"id": "b", "claim": "c", "label": "not_found"}]


def test_agreement_uses_only_labelled_claims_and_reports_kappa() -> None:
    results = [
        {
            "claims": [
                _claim("supported", human="supported"),
                _claim("supported", human="not_found"),
                _claim("not_found", human="not_found"),
                _claim("contradicted"),  # not labelled
            ]
        }
    ]

    report = agreement(results)

    assert report["labelled"] == 3 and report["agreement"] == 0.667
    assert report["disagreements"] == [{"judge": "supported", "human": "not_found"}]
    assert 0 < report["cohen_kappa"] < 1
    assert agreement([{"claims": []}]) == {"labelled": 0}


def test_quotes_joined_with_ellipses_need_every_fragment() -> None:
    assert quote_found('"job_id": 12, ... "experience_years_min": 0', EVIDENCE)
    assert quote_found('"job_id": 12 … "hồ chí minh"', EVIDENCE)
    assert not quote_found('"job_id": 12 ... "experience_years_min": 3', EVIDENCE)
