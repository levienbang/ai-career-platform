"""The search text a CV profile is matched with (used by evaluate_abstain)."""

from app.schemas.cv import CVExtraction, RecognizedSkill


def build_cv_query(profile: CVExtraction, recognized: dict[int, RecognizedSkill]) -> str:
    parts = [
        profile.summary or "",
        ", ".join(item.skill for item in recognized.values()),
        "\n".join(profile.projects),
        "\n".join(profile.experience),
        "\n".join(profile.education),
    ]
    return "\n".join(part.strip() for part in parts if part.strip())[:2000]
