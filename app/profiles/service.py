"""Saved chat-user profiles: written from a CV, read by the chat's profile tools.

Writing goes through the same checks as CV match: extraction, the evidence check
(``recognize_cv_skills``) and the minimum-skills gate. Only the extracted facts are kept;
the PDF and CV text are not. Matching reuses CV match's scoring (semantic similarity and
skill coverage), with optional filters on location and on jobs added recently.
"""

import unicodedata
from datetime import UTC, datetime, timedelta
from typing import Protocol

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from app.config import Settings
from app.cv.gap import compute_job_gap, recognize_cv_skills
from app.cv.pdf import PDFTextLoader
from app.db.models import Job, JobSkill, UserProfile
from app.db.repositories import JobRepository
from app.ingestion.normalizer import SkillNormalizer
from app.retrieval.types import SearchHit
from app.schemas.cv import CVExtraction, CVMatchedJob
from app.schemas.profile import ProfileSaveResult, ProfileSkill, ProfileToolRun, UserProfileOut
from app.tracing import traced_span

SUMMARY_CHARS = 500
CHAT_EVIDENCE = "Stated by the user in the chat"
# Dense hits read for semantic similarity; jobs outside them score 0 on that part.
SEMANTIC_POOL = 200
# Jobs read from the database when a location or recency filter applies.
FILTERED_POOL = 300
MAX_SINCE_DAYS = 90

# Spellings people use for the cities jobs are stored under (lowercase, as published).
CITY_ALIASES = {
    "hồ chí minh": ("hồ chí minh", "hcm", "sài gòn"),
    "hà nội": ("hà nội",),
    "đà nẵng": ("đà nẵng",),
    "remote": ("remote", "từ xa"),
}
_CITY_KEYS = {
    "hcm": "hồ chí minh",
    "tphcm": "hồ chí minh",
    "tp hcm": "hồ chí minh",
    "tp.hcm": "hồ chí minh",
    "sai gon": "hồ chí minh",
    "saigon": "hồ chí minh",
    "ho chi minh": "hồ chí minh",
    "hn": "hà nội",
    "ha noi": "hà nội",
    "hanoi": "hà nội",
    "da nang": "đà nẵng",
    "danang": "đà nẵng",
    "dn": "đà nẵng",
    "tu xa": "remote",
    "wfh": "remote",
}


class DenseSearchBackend(Protocol):
    def search(self, query: str, *, limit: int = 5) -> list[SearchHit]: ...


class CVExtractor(Protocol):
    def extract(self, text: str) -> CVExtraction: ...


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return " ".join("".join(c for c in text if unicodedata.category(c) != "Mn").split())


def location_patterns(location: str) -> tuple[str, ...]:
    """LIKE patterns for a city as people type it: "HCM", "Sài Gòn" -> hồ chí minh, hcm, ..."""
    text = " ".join(location.casefold().split())
    if text in CITY_ALIASES:
        return CITY_ALIASES[text]
    plain = _plain(text)
    for key, city in _CITY_KEYS.items():
        if plain == key:
            return CITY_ALIASES[city]
    for city, spellings in CITY_ALIASES.items():
        if plain == _plain(city):
            return spellings
    return (text,)


def to_out(profile: UserProfile) -> UserProfileOut:
    return UserProfileOut(
        user_id=profile.user_id,
        skills=[ProfileSkill.model_validate(item) for item in profile.skills],
        years_experience=profile.years_experience,
        desired_roles=list(profile.desired_roles or []),
        locations=list(profile.locations or []),
        summary=profile.summary,
        source=profile.source,
        updated_at=profile.updated_at,
    )


def profile_brief(profile: UserProfileOut) -> str:
    """One line for the chat's system prompt; fields the CV did not state are left out."""
    names = [
        item.skill + (" (said in chat)" if item.source == "chat" else "") for item in profile.skills
    ]
    parts = ["skills: " + (", ".join(names) or "none yet")]
    if profile.years_experience is not None:
        parts.append(f"{profile.years_experience} years of experience")
    if profile.desired_roles:
        parts.append("wants: " + ", ".join(profile.desired_roles))
    if profile.locations:
        parts.append("locations: " + ", ".join(profile.locations))
    when = profile.updated_at.date().isoformat() if profile.updated_at else "unknown date"
    return f"The user has a saved profile (updated {when}): " + "; ".join(parts) + "."


class ProfileService:
    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings

    def get(self, user_id: str) -> UserProfileOut | None:
        profile = self.session.get(UserProfile, user_id)
        return to_out(profile) if profile else None

    def delete(self, user_id: str) -> bool:
        profile = self.session.get(UserProfile, user_id)
        if profile is None:
            return False
        self.session.delete(profile)
        self.session.commit()
        return True

    def save_from_cv(
        self,
        user_id: str,
        content: bytes,
        *,
        loader: PDFTextLoader,
        extractor: CVExtractor,
        max_pages: int,
    ) -> ProfileSaveResult:
        # One trace per upload with a timed span per step (no CV content is sent).
        with traced_span(self.settings, "profile_cv"):
            with traced_span(self.settings, "pdf_text"):
                cv_text = loader.load(content, max_pages=max_pages)
            with traced_span(self.settings, "cv_extract"):
                extracted = extractor.extract(cv_text)
            with traced_span(self.settings, "recognize_skills"):
                recognized, _ = recognize_cv_skills(self.session, extracted, cv_text)
        names = sorted(item.skill for item in recognized.values())
        minimum = self.settings.cv_match_min_skills
        if len(recognized) < minimum:
            return ProfileSaveResult(
                saved=False,
                recognized_skills=names,
                notice=(
                    f"CV has {len(recognized)} skill(s) that jobs on this platform ask for "
                    f"(at least {minimum} needed); the platform lists IT jobs only. "
                    "Nothing was saved."
                ),
            )
        skills = [
            {"skill_id": skill_id, "skill": item.skill, "evidence": item.evidence, "source": "cv"}
            for skill_id, item in recognized.items()
        ]
        profile = self.session.get(UserProfile, user_id) or UserProfile(user_id=user_id)
        # A new CV replaces what the old CV said, but keeps skills the user added in chat.
        kept = [
            item
            for item in profile.skills or []
            if item.get("source") == "chat" and item["skill_id"] not in recognized
        ]
        profile.skills = sorted([*skills, *kept], key=lambda item: item["skill"])
        profile.years_experience = extracted.years_experience
        profile.desired_roles = extracted.desired_roles
        profile.locations = extracted.locations
        profile.summary = (extracted.summary or "")[:SUMMARY_CHARS] or None
        profile.source = "cv"
        profile.updated_at = datetime.now(UTC)
        self.session.add(profile)
        self.session.commit()
        return ProfileSaveResult(saved=True, profile=to_out(profile), recognized_skills=names)

    def update(
        self,
        user_id: str,
        *,
        add_skills: list[str] = (),
        remove_skills: list[str] = (),
        desired_roles: list[str] | None = None,
        locations: list[str] | None = None,
        years_experience: int | None = None,
    ) -> ProfileToolRun:
        """Apply what the user said about themselves in the chat; creates the profile if
        there is none. Skills are mapped to the taxonomy; names no job asks for are refused."""
        args = {
            key: value
            for key, value in {
                "add_skills": list(add_skills),
                "remove_skills": list(remove_skills),
                "desired_roles": desired_roles,
                "locations": locations,
                "years_experience": years_experience,
            }.items()
            if value not in (None, [])
        }
        profile = self.session.get(UserProfile, user_id)
        created = profile is None
        if created:
            profile = UserProfile(user_id=user_id, skills=[], source="chat")
        normalizer = SkillNormalizer(self.session)
        market = set(self.session.scalars(select(JobSkill.skill_id).distinct()))
        skills = [dict(item) for item in profile.skills or []]
        changes: list[str] = []
        rejected: list[str] = []
        for name in remove_skills:
            skill = normalizer.resolve(name)
            wanted = skill.id if skill else None
            before = len(skills)
            skills = [
                item
                for item in skills
                if item["skill_id"] != wanted and item["skill"].casefold() != name.casefold()
            ]
            if len(skills) < before:
                changes.append(f"removed skill {skill.canonical_name if skill else name}")
        have = {item["skill_id"] for item in skills}
        for name in add_skills:
            skill = normalizer.resolve(name)
            if skill is None or skill.id not in market:
                rejected.append(name)
            elif skill.id not in have:
                have.add(skill.id)
                skills.append(
                    {
                        "skill_id": skill.id,
                        "skill": skill.canonical_name,
                        "evidence": CHAT_EVIDENCE,
                        "source": "chat",
                    }
                )
                changes.append(f"added skill {skill.canonical_name}")
        if desired_roles is not None and desired_roles != list(profile.desired_roles or []):
            profile.desired_roles = desired_roles
            changes.append("desired roles: " + (", ".join(desired_roles) or "none"))
        if locations is not None and locations != list(profile.locations or []):
            profile.locations = locations
            changes.append("locations: " + (", ".join(locations) or "none"))
        if years_experience is not None and years_experience != profile.years_experience:
            profile.years_experience = years_experience
            changes.append(f"years of experience: {years_experience}")
        notice = None
        if rejected:
            notice = "Not added (no job on the platform asks for it): " + ", ".join(rejected) + "."
        if not changes:
            self.session.rollback()
            return ProfileToolRun(
                tool="update_profile",
                args=args,
                rejected_skills=rejected,
                notice=notice or "Nothing changed.",
            )
        profile.skills = sorted(skills, key=lambda item: item["skill"])
        profile.updated_at = datetime.now(UTC)
        self.session.add(profile)
        self.session.commit()
        if created:
            changes.insert(0, "created a profile from the chat (no CV yet)")
        return ProfileToolRun(
            tool="update_profile",
            args=args,
            changes=changes,
            rejected_skills=rejected,
            notice=notice,
        )

    def match(
        self,
        user_id: str,
        dense: DenseSearchBackend,
        *,
        location: str | None = None,
        since_days: int | None = None,
        limit: int = 5,
    ) -> ProfileToolRun:
        args = {"location": location, "since_days": since_days, "limit": limit}
        profile = self.get(user_id)
        if profile is None:
            return ProfileToolRun(
                tool="match_my_cv", args=args, notice="No saved profile: ask for a CV upload."
            )
        skill_ids = {item.skill_id for item in profile.skills}
        query = "\n".join(
            part
            for part in (
                profile.summary or "",
                ", ".join(item.skill for item in profile.skills),
                ", ".join(profile.desired_roles),
            )
            if part
        )
        filtered = bool(location or since_days)
        hits = dense.search(
            query, limit=SEMANTIC_POOL if filtered else self.settings.cv_match_candidates
        )
        semantic = {hit.job_id: hit.score for hit in hits}
        if filtered:
            jobs = self._filtered_jobs(location, since_days)
        else:
            jobs = JobRepository(self.session).get_many(list(semantic))
        weight = self.settings.cv_match_semantic_weight
        matches = []
        for job in jobs:
            gap = compute_job_gap(job, skill_ids)
            score = semantic.get(job.id, 0.0)
            matches.append(
                CVMatchedJob(
                    **gap.model_dump(),
                    company=job.company.name if job.company else None,
                    location=job.location,
                    final_score=round(weight * score + (1 - weight) * gap.fit_score, 4),
                    semantic_score=score,
                )
            )
        matches.sort(key=lambda item: (-item.final_score, -item.semantic_score, item.job_id))
        notice = None
        if not matches:
            notice = "No job matches these filters." if filtered else "No job matches."
        return ProfileToolRun(tool="match_my_cv", args=args, matches=matches[:limit], notice=notice)

    def _filtered_jobs(self, location: str | None, since_days: int | None) -> list[Job]:
        statement = select(Job).options(
            selectinload(Job.skills).selectinload(JobSkill.skill), selectinload(Job.company)
        )
        if location:
            statement = statement.where(
                or_(
                    *(Job.location.ilike(f"%{pattern}%") for pattern in location_patterns(location))
                )
            )
        if since_days:
            days = min(since_days, MAX_SINCE_DAYS)
            statement = statement.where(Job.ingested_at >= datetime.now(UTC) - timedelta(days=days))
        statement = statement.order_by(Job.ingested_at.desc()).limit(FILTERED_POOL)
        return list(self.session.scalars(statement))

    def gaps(self, user_id: str, job_ids: list[int]) -> ProfileToolRun:
        args = {"job_ids": job_ids}
        profile = self.get(user_id)
        if profile is None:
            return ProfileToolRun(
                tool="skill_gap_for", args=args, notice="No saved profile: ask for a CV upload."
            )
        skill_ids = {item.skill_id for item in profile.skills}
        jobs = JobRepository(self.session).get_many(job_ids)
        found = {job.id for job in jobs}
        missing = [job_id for job_id in job_ids if job_id not in found]
        return ProfileToolRun(
            tool="skill_gap_for",
            args=args,
            gaps=[compute_job_gap(job, skill_ids) for job in jobs],
            notice=f"No job with ID {', '.join(map(str, missing))}." if missing else None,
        )
