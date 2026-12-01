"""Recognising CV skills: evidence in the CV text and a job on the platform asking for it.

Scoring jobs against a CV is tested through saved profiles (test_profile.py).
"""

from app.cv.gap import recognize_cv_skills
from app.db.models import Job, JobSkill, RequirementType
from app.schemas.cv import CVExtraction, CVSkillClaim


def test_recognized_skills_need_evidence_and_a_job_asking_for_them(db_session, taxonomy):
    job = Job(title="AI", description="Python", content_hash="1" * 64)
    job.skills.append(JobSkill(skill=taxonomy["Python"], requirement_type=RequirementType.REQUIRED))
    db_session.add(job)
    db_session.commit()
    profile = CVExtraction(
        skills=[
            CVSkillClaim(name="Python", evidence="Python"),
            CVSkillClaim(name="Jetson Nano", evidence="Jetson Nano"),
        ]
    )

    recognized, unknown = recognize_cv_skills(db_session, profile, "Python and Jetson Nano")

    assert [item.skill for item in recognized.values()] == ["Python"]
    assert unknown == {"Jetson Nano"}
    no_market = CVExtraction(skills=[CVSkillClaim(name="FastAPI", evidence="FastAPI")])
    _, no_market_unknown = recognize_cv_skills(db_session, no_market, "FastAPI")
    assert no_market_unknown == {"FastAPI"}  # in the taxonomy, but no job asks for it
