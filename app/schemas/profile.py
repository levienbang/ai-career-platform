from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.cv import CVMatchedJob, JobGap


class ProfileSkill(BaseModel):
    skill_id: int
    skill: str
    evidence: str


class UserProfileOut(BaseModel):
    user_id: str
    skills: list[ProfileSkill]
    years_experience: int | None = None
    desired_roles: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    summary: str | None = None
    source: str
    updated_at: datetime | None = None


class ProfileSaveResult(BaseModel):
    """``saved`` is False, with a ``notice``, when the CV fails the minimum-skills gate."""

    saved: bool
    profile: UserProfileOut | None = None
    recognized_skills: list[str] = Field(default_factory=list)
    notice: str | None = None


class ProfileToolRun(BaseModel):
    """One profile tool call in a chat turn: its arguments and what it found."""

    tool: str
    args: dict = Field(default_factory=dict)
    matches: list[CVMatchedJob] = Field(default_factory=list)
    gaps: list[JobGap] = Field(default_factory=list)
    notice: str | None = None
