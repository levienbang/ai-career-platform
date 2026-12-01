import pytest

from app.cv.pdf import CVPDFError, validate_cv_pdf


@pytest.mark.parametrize(
    ("content", "filename", "mime"),
    [(b"", "cv.pdf", "application/pdf"), (b"%PDF-x", "cv.txt", "text/plain")],
)
def test_reject_invalid_pdf(content, filename, mime):
    with pytest.raises(CVPDFError):
        validate_cv_pdf(content, filename=filename, content_type=mime, max_bytes=100)


def test_reject_oversized_pdf():
    with pytest.raises(CVPDFError, match="size"):
        validate_cv_pdf(
            b"%PDF-" + b"x" * 101,
            filename="cv.pdf",
            content_type="application/pdf",
            max_bytes=100,
        )
