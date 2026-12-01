"""A chat user's saved profile: written from a CV, read and deleted by the chat app."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Path, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.cv.extractor import CVExtractorError, LangChainCVExtractor
from app.cv.pdf import (
    CVPDFError,
    PDFParserUnavailableError,
    build_cv_pdf_loader,
    validate_cv_pdf,
)
from app.db.session import get_db
from app.profiles.service import ProfileService
from app.schemas.profile import ProfileSaveResult, UserProfileOut
from app.security import PaidCallLimit, ServiceKey

router = APIRouter(prefix="/profile", tags=["profile"], dependencies=[ServiceKey])

UserId = Annotated[str, Path(min_length=1, max_length=255)]


def get_profile_service(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ProfileService:
    return ProfileService(db, settings)


@router.post("/cv", response_model=ProfileSaveResult, dependencies=[PaidCallLimit])
async def save_cv_profile(
    file: Annotated[UploadFile, File()],
    user_id: Annotated[str, Form(min_length=1, max_length=255)],
    settings: Annotated[Settings, Depends(get_settings)],
    service: Annotated[ProfileService, Depends(get_profile_service)],
) -> ProfileSaveResult:
    """Extract the CV, check its skills against the job taxonomy and save the profile.

    A CV under CV_MATCH_MIN_SKILLS taxonomy skills is not saved (``saved: false``).
    """
    content = await file.read(settings.max_cv_bytes + 1)
    await file.close()
    try:
        validate_cv_pdf(
            content,
            filename=file.filename or "",
            content_type=file.content_type or "",
            max_bytes=settings.max_cv_bytes,
        )
        extractor = LangChainCVExtractor(settings)
        return await run_in_threadpool(
            service.save_from_cv,
            user_id,
            content,
            loader=build_cv_pdf_loader(settings),
            extractor=extractor,
            max_pages=settings.max_cv_pages,
        )
    except CVPDFError as error:
        code = 413 if len(content) > settings.max_cv_bytes else 400
        raise HTTPException(status_code=code, detail=str(error)) from error
    except (CVExtractorError, PDFParserUnavailableError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.get("/{user_id}", response_model=UserProfileOut)
def get_profile(
    user_id: UserId, service: Annotated[ProfileService, Depends(get_profile_service)]
) -> UserProfileOut:
    profile = service.get(user_id)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No saved profile")
    return profile


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_profile(
    user_id: UserId, service: Annotated[ProfileService, Depends(get_profile_service)]
) -> None:
    if not service.delete(user_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No saved profile")
