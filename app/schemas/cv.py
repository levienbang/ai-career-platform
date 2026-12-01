from pydantic import BaseModel, Field


class CVSkillClaim(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    evidence: str = Field(min_length=1, max_length=300)


class CVExtraction(BaseModel):
    summary: str | None = None
    experience: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    skills: list[CVSkillClaim] = Field(default_factory=list)


class RecognizedSkill(BaseModel):
    skill: str
    evidence: str


class GapSkill(BaseModel):
    skill: str
    frequency: float = Field(ge=0, le=1)


class JobGap(BaseModel):
    job_id: int
    title: str
    matched_skills: list[str]
    missing_required_skills: list[str]
    missing_preferred_skills: list[str]
    required_coverage: float | None = Field(default=None, ge=0, le=1)
    preferred_coverage: float | None = Field(default=None, ge=0, le=1)
    fit_score: float = Field(ge=0, le=1)


class CVMatchedJob(JobGap):
    """A job gap ranked by `final_score`, which blends semantic similarity and `fit_score`."""

    company: str | None
    location: str | None
    final_score: float
    semantic_score: float


class CVSkillsReport(BaseModel):
    recognized_skills: list[RecognizedSkill]
    unrecognized_skills: list[str]


class CVGapReport(CVSkillsReport):
    profile: CVExtraction
    jobs: list[JobGap]
    # Most frequently missing first: what to learn next across the chosen jobs.
    missing_required_skills: list[GapSkill]
    missing_preferred_skills: list[GapSkill]


class CVMatchReport(CVSkillsReport):
    query: str
    jobs: list[CVMatchedJob]
    # Set, with no jobs, when the CV has too few skills from the job taxonomy to match.
    notice: str | None = None
