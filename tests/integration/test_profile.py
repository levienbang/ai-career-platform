"""Saved chat-user profiles: the save gate, matching with filters, gaps and the API."""

from datetime import UTC, datetime, timedelta

from app.api.agent import get_chatbot
from app.api.profile import get_profile_service
from app.config import Settings, get_settings
from app.db.models import Job, JobSkill, RequirementType, UserProfile
from app.main import app
from app.profiles.service import ProfileService, location_patterns, profile_brief
from app.profiles.tools import UserProfileTools
from app.retrieval.types import SearchHit
from app.schemas.cv import CVExtraction, CVSkillClaim

CV_TEXT = "Python, Docker, PostgreSQL and FastAPI in production"


class Loader:
    def load(self, content, *, max_pages):
        return CV_TEXT


class Extractor:
    def __init__(self, names=("Python", "Docker", "PostgreSQL")):
        self.names = names

    def extract(self, text):
        return CVExtraction(
            summary="Backend developer",
            skills=[CVSkillClaim(name=name, evidence=name) for name in self.names],
            years_experience=2,
            locations=["Hồ Chí Minh"],
        )


class Dense:
    def __init__(self, scores):
        self.scores = scores
        self.calls = 0

    def search(self, query, *, limit):
        self.calls += 1
        return [
            SearchHit(
                job_id=job_id,
                score=score,
                title="t",
                company=None,
                location=None,
                employment_type=None,
                experience_years_min=None,
                required_skills=[],
                preferred_skills=[],
            )
            for job_id, score in self.scores
        ]


def _jobs(db_session, taxonomy):
    """Three jobs: HCM backend (Python, Docker), HN data (PostgreSQL, Kubernetes-less), new HCM."""
    now = datetime.now(UTC)
    specs = [
        ("Backend HCM", "hồ chí minh", ["Python", "Docker"], now - timedelta(days=30)),
        ("Data HN", "hà nội", ["PostgreSQL", "FastAPI"], now - timedelta(days=30)),
        ("New backend HCM", "tp hcm", ["Python"], now - timedelta(hours=3)),
    ]
    jobs = []
    for index, (title, location, skills, when) in enumerate(specs, 1):
        job = Job(
            title=title,
            description=title,
            location=location,
            content_hash=str(index) * 64,
            ingested_at=when,
        )
        for name in skills:
            job.skills.append(
                JobSkill(skill=taxonomy[name], requirement_type=RequirementType.REQUIRED)
            )
        jobs.append(job)
    db_session.add_all(jobs)
    db_session.commit()
    return jobs


def _save(db_session, settings=None, extractor=None):
    service = ProfileService(db_session, settings or Settings(cv_match_min_skills=3))
    return service, service.save_from_cv(
        "alice", b"%PDF-", loader=Loader(), extractor=extractor or Extractor(), max_pages=5
    )


def test_cv_with_enough_platform_skills_is_saved_without_its_text(db_session, taxonomy):
    _jobs(db_session, taxonomy)

    _, result = _save(db_session)

    assert result.saved
    assert result.recognized_skills == ["Docker", "PostgreSQL", "Python"]
    stored = db_session.get(UserProfile, "alice")
    assert [item["skill"] for item in stored.skills] == ["Docker", "PostgreSQL", "Python"]
    assert stored.years_experience == 2 and stored.desired_roles == []
    assert CV_TEXT not in str(stored.__dict__)  # only extracted facts are kept


def test_cv_under_the_skill_gate_is_not_saved(db_session, taxonomy):
    _jobs(db_session, taxonomy)

    _, result = _save(db_session, extractor=Extractor(names=("Python",)))

    assert not result.saved and "at least 3" in result.notice
    assert db_session.get(UserProfile, "alice") is None


def test_saving_again_replaces_the_profile(db_session, taxonomy):
    _jobs(db_session, taxonomy)
    _save(db_session)

    _, result = _save(db_session, extractor=Extractor(names=("Python", "Docker", "FastAPI")))

    assert [item.skill for item in result.profile.skills] == ["Docker", "FastAPI", "Python"]
    assert db_session.query(UserProfile).count() == 1


def test_match_scores_jobs_by_similarity_and_skill_coverage(db_session, taxonomy):
    jobs = _jobs(db_session, taxonomy)
    service, _ = _save(db_session)
    dense = Dense([(jobs[1].id, 0.9), (jobs[0].id, 0.8)])

    run = service.match("alice", dense, limit=5)

    assert [job.job_id for job in run.matches] == [jobs[0].id, jobs[1].id]
    assert run.matches[0].fit_score == 1.0  # Python and Docker both covered
    assert run.matches[1].missing_required_skills == ["FastAPI"]


def test_match_filters_by_city_spelling_and_by_recent_jobs(db_session, taxonomy):
    jobs = _jobs(db_session, taxonomy)
    service, _ = _save(db_session)

    in_hcm = service.match("alice", Dense([]), location="HCM")
    new_today = service.match("alice", Dense([]), since_days=1)

    assert {job.job_id for job in in_hcm.matches} == {jobs[0].id, jobs[2].id}
    assert [job.job_id for job in new_today.matches] == [jobs[2].id]


def test_tools_without_a_profile_say_so(db_session, taxonomy):
    service = ProfileService(db_session, Settings())

    assert "No saved profile" in service.match("bob", Dense([])).notice
    assert "No saved profile" in service.gaps("bob", [1]).notice


def test_gaps_list_missing_skills_and_unknown_ids(db_session, taxonomy):
    jobs = _jobs(db_session, taxonomy)
    service, _ = _save(db_session, extractor=Extractor(names=("Python", "Docker", "FastAPI")))

    run = service.gaps("alice", [jobs[1].id, 999])

    assert run.gaps[0].missing_required_skills == ["PostgreSQL"]
    assert run.notice == "No job with ID 999."


def test_user_tools_build_dense_search_only_when_matching(db_session, taxonomy):
    _jobs(db_session, taxonomy)
    service, _ = _save(db_session)
    built = []
    tools = UserProfileTools(service, "alice", lambda: built.append(1) or Dense([]))

    assert "Docker, PostgreSQL, Python" in tools.brief()
    assert built == []
    tools.match(location=None, since_days=None, limit=3)
    assert built == [1]


def test_location_patterns_and_brief_leave_out_unknown_fields(db_session, taxonomy):
    assert location_patterns("Sài Gòn") == ("hồ chí minh", "hcm", "sài gòn")
    assert location_patterns("HN") == ("hà nội",)
    assert location_patterns("Cần Thơ") == ("cần thơ",)
    _jobs(db_session, taxonomy)
    _, result = _save(db_session)
    brief = profile_brief(result.profile)
    assert "2 years" in brief and "locations: Hồ Chí Minh" in brief
    assert "wants" not in brief  # no desired roles in the CV


def test_profile_api_needs_the_service_key_when_configured(client, db_session, taxonomy):
    _jobs(db_session, taxonomy)
    _save(db_session)
    settings = Settings(chat_service_key="secret")
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_profile_service] = lambda: ProfileService(db_session, settings)
    app.dependency_overrides[get_chatbot] = lambda: None  # never reached without the key
    try:
        assert client.get("/profile/alice").status_code == 401
        ok = client.get("/profile/alice", headers={"X-Service-Key": "secret"})
        assert ok.status_code == 200 and ok.json()["user_id"] == "alice"
        chat = client.post("/agent/chat", json={"message": "hi", "user_id": "alice"})
        assert chat.status_code == 401
        deleted = client.delete("/profile/alice", headers={"X-Service-Key": "secret"})
        assert deleted.status_code == 204
        missing = client.get("/profile/alice", headers={"X-Service-Key": "secret"})
        assert missing.status_code == 404
    finally:
        app.dependency_overrides.pop(get_settings, None)
        app.dependency_overrides.pop(get_profile_service, None)
        app.dependency_overrides.pop(get_chatbot, None)


def test_update_adds_platform_skills_from_chat_and_refuses_others(db_session, taxonomy):
    _jobs(db_session, taxonomy)
    service, _ = _save(db_session)

    run = service.update("alice", add_skills=["FastAPI", "Excel", "python"])

    assert run.changes == ["added skill FastAPI"]  # Python is already there from the CV
    assert run.rejected_skills == ["Excel"] and "Excel" in run.notice
    skills = {item.skill: item for item in service.get("alice").skills}
    assert skills["FastAPI"].source == "chat" and skills["Python"].source == "cv"
    assert "FastAPI (said in chat)" in profile_brief(service.get("alice"))


def test_update_removes_skills_and_replaces_roles_cities_and_years(db_session, taxonomy):
    _jobs(db_session, taxonomy)
    service, _ = _save(db_session)

    run = service.update(
        "alice",
        remove_skills=["Docker"],
        desired_roles=["DevOps Engineer"],
        locations=["Hà Nội"],
        years_experience=3,
    )

    profile = service.get("alice")
    assert run.changes == [
        "removed skill Docker",
        "desired roles: DevOps Engineer",
        "locations: Hà Nội",
        "years of experience: 3",
    ]
    assert [item.skill for item in profile.skills] == ["PostgreSQL", "Python"]
    assert profile.desired_roles == ["DevOps Engineer"] and profile.locations == ["Hà Nội"]
    assert profile.years_experience == 3


def test_update_without_changes_writes_nothing(db_session, taxonomy):
    _jobs(db_session, taxonomy)
    service, saved = _save(db_session)

    run = service.update("alice", add_skills=["Python"], locations=["Hồ Chí Minh"])

    assert run.changes == [] and run.notice == "Nothing changed."
    stored = service.get("alice").updated_at.replace(tzinfo=None)
    assert stored == saved.profile.updated_at.replace(tzinfo=None)


def test_update_creates_a_chat_profile_when_there_is_no_cv(db_session, taxonomy):
    _jobs(db_session, taxonomy)
    service = ProfileService(db_session, Settings())

    run = service.update("bob", add_skills=["Python", "Docker"], locations=["HCM"])

    assert run.changes[0].startswith("created a profile")
    stored = db_session.get(UserProfile, "bob")
    assert stored.source == "chat" and {item["source"] for item in stored.skills} == {"chat"}


def test_a_new_cv_keeps_skills_added_in_chat(db_session, taxonomy):
    _jobs(db_session, taxonomy)
    service, _ = _save(db_session)
    service.update("alice", add_skills=["FastAPI"])

    _, result = _save(db_session, extractor=Extractor(names=("Python", "Docker", "PostgreSQL")))

    sources = {item.skill: item.source for item in result.profile.skills}
    assert sources == {"Docker": "cv", "FastAPI": "chat", "PostgreSQL": "cv", "Python": "cv"}
