from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.config import Settings
from app.cv.pdf import (
    CVPDFError,
    EmptyPDFTextError,
    GeminiOCRPDFTextLoader,
    OCRFallbackPDFTextLoader,
    PdfiumTextLoader,
    build_cv_pdf_loader,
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


def _pdf(*page_texts: str) -> bytes:
    """A real PDF with one page per text; an empty text is a page with no text layer."""
    import io

    import pypdfium2
    import pypdfium2.raw as pdfium_c

    document = pypdfium2.PdfDocument.new()
    font = pdfium_c.FPDFText_LoadStandardFont(document.raw, b"Helvetica")
    for text in page_texts:
        page = document.new_page(300, 200)
        if text:
            obj = pdfium_c.FPDFPageObj_NewTextObj(document.raw, b"Helvetica", 10)
            encoded = (text + "\x00").encode("utf-16-le")
            buffer = (pdfium_c.FPDF_WCHAR * (len(encoded) // 2)).from_buffer_copy(encoded)
            pdfium_c.FPDFText_SetText(obj, buffer)
            pdfium_c.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 10, 100)
            pdfium_c.FPDFPage_InsertObject(page.raw, obj)
            pdfium_c.FPDFPage_GenerateContent(page.raw)
        page.close()
    del font
    out = io.BytesIO()
    document.save(out)
    document.close()
    return out.getvalue()


def _scanned_pdf(pages: int = 1) -> bytes:
    return _pdf(*[""] * pages)


CV_LINE = "Backend developer: Python, Docker, PostgreSQL & FastAPI in production"


def test_pdfium_reads_the_text_layer_of_every_page() -> None:
    text = PdfiumTextLoader().load(_pdf(CV_LINE, "Skills: Kubernetes"), max_pages=5)

    assert CV_LINE in text and "Kubernetes" in text
    assert "\r" not in text and "\x00" not in text


def test_pdfium_treats_a_scan_or_a_few_stamped_words_as_no_text() -> None:
    for content in (_scanned_pdf(), _pdf("Nguyen Van A")):
        with pytest.raises(EmptyPDFTextError):
            PdfiumTextLoader().load(content, max_pages=5)


def test_pdfium_rejects_broken_pdfs_and_the_page_limit() -> None:
    with pytest.raises(CVPDFError, match="invalid"):
        PdfiumTextLoader().load(b"%PDF-broken", max_pages=5)
    with pytest.raises(CVPDFError, match="page limit"):
        PdfiumTextLoader().load(_pdf(CV_LINE, CV_LINE, CV_LINE), max_pages=2)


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
        PdfiumTextLoader().load(content, max_pages=5)
    text = OCRFallbackPDFTextLoader(PdfiumTextLoader(), _gemini(client)).load(content, max_pages=5)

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
