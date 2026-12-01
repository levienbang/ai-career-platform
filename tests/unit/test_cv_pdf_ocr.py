from io import BytesIO
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.config import Settings
from app.cv.pdf import (
    CVPDFError,
    DoclingPDFTextLoader,
    EmptyPDFTextError,
    GeminiOCRPDFTextLoader,
    OCRFallbackPDFTextLoader,
    PDFParserUnavailableError,
    build_cv_pdf_loader,
    markdown_to_text,
)


class StubLoader:
    def __init__(self, result: str | Exception) -> None:
        self.result = result
        self.calls = 0

    def load(self, content: bytes, *, max_pages: int) -> str:
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_docling_image_placeholder_counts_as_no_text() -> None:
    assert markdown_to_text("<!-- image -->") == ""
    assert markdown_to_text("# CV\n<!-- image -->\nPython") == "# CV\n\nPython"


def test_text_layer_is_used_without_ocr() -> None:
    ocr = StubLoader("ocr text")
    loader = OCRFallbackPDFTextLoader(StubLoader("native text"), ocr)

    assert loader.load(b"%PDF-", max_pages=5) == "native text"
    assert ocr.calls == 0


def test_empty_text_layer_falls_back_to_ocr() -> None:
    loader = OCRFallbackPDFTextLoader(
        StubLoader(EmptyPDFTextError("empty")), StubLoader("Kỹ năng: Python")
    )

    assert loader.load(b"%PDF-", max_pages=5) == "Kỹ năng: Python"


def test_invalid_pdf_never_reaches_ocr() -> None:
    ocr = StubLoader("ocr text")
    loader = OCRFallbackPDFTextLoader(StubLoader(CVPDFError("broken")), ocr)

    with pytest.raises(CVPDFError, match="broken"):
        loader.load(b"%PDF-", max_pages=5)
    assert ocr.calls == 0


def test_unavailable_ocr_keeps_the_no_text_error() -> None:
    loader = OCRFallbackPDFTextLoader(
        StubLoader(EmptyPDFTextError("empty")), StubLoader(PDFParserUnavailableError("no mac"))
    )

    with pytest.raises(EmptyPDFTextError, match="no extractable text"):
        loader.load(b"%PDF-", max_pages=5)


def test_disabled_or_unkeyed_ocr_keeps_the_no_text_error() -> None:
    keyed = SecretStr("k")
    assert build_cv_pdf_loader(Settings(_env_file=None, embedding_api_key=keyed)).ocr
    for settings in (
        Settings(_env_file=None, cv_ocr_enabled=False, embedding_api_key=keyed),
        Settings(_env_file=None, embedding_api_key=None),
    ):
        loader = build_cv_pdf_loader(settings)
        assert loader.ocr is None
        loader.primary = StubLoader(EmptyPDFTextError("PDF has no extractable text"))
        with pytest.raises(EmptyPDFTextError):
            loader.load(b"%PDF-", max_pages=5)


def _scanned_pdf(pages: int = 1) -> bytes:
    from PIL import Image

    images = [Image.new("RGB", (300, 200), "white") for _ in range(pages)]
    buffer = BytesIO()
    images[0].save(buffer, "PDF", save_all=True, append_images=images[1:])
    return buffer.getvalue()


class FakeGemini:
    """Records the request; answers with ``text`` or raises ``error``."""

    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.requests: list[dict] = []
        self.models = SimpleNamespace(generate_content=self._generate)
        self.text, self.error = text, error

    def _generate(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


def _gemini(client: FakeGemini) -> GeminiOCRPDFTextLoader:
    return GeminiOCRPDFTextLoader("k", "gemini-test", timeout_seconds=5, client=client)


def test_scanned_pdf_is_sent_to_gemini_as_one_pdf() -> None:
    client = FakeGemini("NGUYỄN VĂN A\nKỹ năng: Python, Docker")
    content = _scanned_pdf()

    with pytest.raises(EmptyPDFTextError):
        DoclingPDFTextLoader().load(content, max_pages=5)
    text = OCRFallbackPDFTextLoader(DoclingPDFTextLoader(), _gemini(client)).load(
        content, max_pages=5
    )

    assert text == "NGUYỄN VĂN A\nKỹ năng: Python, Docker"
    request = client.requests[0]
    assert request["model"] == "gemini-test"
    pdf, prompt = request["contents"]
    assert pdf.inline_data.mime_type == "application/pdf" and pdf.inline_data.data == content
    assert "Transcribe all text" in prompt


def test_ocr_enforces_the_page_limit_before_calling_gemini() -> None:
    client = FakeGemini("text")

    with pytest.raises(CVPDFError, match="page limit"):
        _gemini(client).load(_scanned_pdf(pages=3), max_pages=2)
    assert client.requests == []


def test_gemini_failures_and_empty_answers_are_errors() -> None:
    with pytest.raises(CVPDFError, match="OCR failed .*TimeoutError"):
        _gemini(FakeGemini(error=TimeoutError())).load(_scanned_pdf(), max_pages=5)
    with pytest.raises(EmptyPDFTextError):
        _gemini(FakeGemini("  ")).load(_scanned_pdf(), max_pages=5)
