from pydantic import BaseModel, Field


class IndexRequest(BaseModel):
    job_id: int | None = Field(default=None, ge=1)


class IndexResponse(BaseModel):
    collection: str
    indexed: int
    deleted: int
