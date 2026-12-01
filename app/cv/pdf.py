import html
import re
from io import BytesIO
from typing import Protocol

# Docling renders a picture with no text layer (a scanned page) as this comment.
_MARKDOWN_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


class CVPDFError(ValueError):
    pass


class EmptyPDFTextError(CVPDFError):
    """The PDF parsed fine but has no text layer, e.g. a scanned CV."""


class PDFParserUnavailableError(RuntimeError):
    pass


class PDFTextLoader(Protocol):
    def load(self, content: bytes, *, max_pages: int) -> str: ...


def markdown_to_text(markdown: str) -> str:
    """Docling escapes HTML entities (``&`` becomes ``&amp;``); evidence checks need raw text."""
    return html.unescape(_MARKDOWN_COMMENT.sub("", markdown)).strip()


class DoclingPDFTextLoader:
    def load(self, content: bytes, *, max_pages: int) -> str:
        try:
            from docling.datamodel.base_models import DocumentStream, InputFormat
            from docling.document_converter import DocumentConverter, NativePdfFormatOption
        except ImportError as error:
            raise PDFParserUnavailableError("Docling PDF parser is unavailable") from error

        try:
            converter = DocumentConverter(
                allowed_formats=[InputFormat.PDF],
                format_options={InputFormat.PDF: NativePdfFormatOption()},
            )
            result = converter.convert(
                DocumentStream(name="cv.pdf", stream=BytesIO(content)),
                max_num_pages=max_pages,
                max_file_size=len(content),
            )
            text = markdown_to_text(result.document.export_to_markdown())
        except Exception as error:
            raise CVPDFError("PDF is invalid, unreadable, or exceeds the page limit") from error
        if not text:
            raise EmptyPDFTextError("PDF has no extractable text")
        return text


class _untraced:
    def __enter__(self):
        return None

    def __exit__(self, *exc) -> bool:
        return False


class GeminiOCRPDFTextLoader:
    """Transcribe a scanned PDF with a Gemini vision model (one request, whole PDF).

    Used only when the PDF has no text layer. It returns plain text, so CV extraction and
    its evidence check (every skill quoted from this text) stay the same as for a normal
    PDF. The scanned CV is sent to Google; ``client`` injects a fake in tests.
    """

    def __init__(
        self, api_key: str, model: str, *, timeout_seconds: float, client=None, settings=None
    ) -> None:
        self.model = model
        self.timeout_ms = int(timeout_seconds * 1000)
        self._client = client
        self._api_key = api_key
        self._settings = settings  # for tracing: model, tokens and latency only

    def _page_count(self, content: bytes) -> int:
        import pypdfium2

        try:
            document = pypdfium2.PdfDocument(content)
        except Exception as error:
            raise CVPDFError("PDF is invalid or unreadable") from error
        try:
            return len(document)
        finally:
            document.close()

    def load(self, content: bytes, *, max_pages: int) -> str:
        if self._page_count(content) > max_pages:
            raise CVPDFError("PDF exceeds the page limit")
        from google.genai import types

        from app.prompts import load_prompt
        from app.tracing import GenerationTrace, traced_generation

        client = self._client
        if client is None:
            from google import genai

            client = genai.Client(
                api_key=self._api_key, http_options=types.HttpOptions(timeout=self.timeout_ms)
            )
        tracing = (
            traced_generation(self._settings, "cv_ocr", self.model)
            if self._settings is not None
            else _untraced()
        )
        try:
            with tracing as trace:
                response = client.models.generate_content(
                    model=self.model,
                    contents=[
                        types.Part.from_bytes(data=content, mime_type="application/pdf"),
                        load_prompt("cv_ocr.md"),
                    ],
                    config=types.GenerateContentConfig(
                        thinking_config=types.ThinkingConfig(thinking_level="low")
                    ),
                )
                usage = getattr(response, "usage_metadata", None)
                if usage is not None and isinstance(trace, GenerationTrace):
                    # Thinking tokens are billed as output.
                    trace.usage(
                        input=usage.prompt_token_count,
                        output=(usage.candidates_token_count or 0)
                        + (usage.thoughts_token_count or 0),
                    )
            text = (response.text or "").strip()
        except Exception as error:
            raise CVPDFError(f"OCR failed on the PDF ({type(error).__name__})") from error
        if not text:
            raise EmptyPDFTextError("PDF has no extractable text, even after OCR")
        return text


class OCRFallbackPDFTextLoader:
    """Read the text layer first; OCR only when it is empty, so normal CVs pay nothing."""

    def __init__(self, primary: PDFTextLoader, ocr: PDFTextLoader | None) -> None:
        self.primary = primary
        self.ocr = ocr

    def load(self, content: bytes, *, max_pages: int) -> str:
        try:
            return self.primary.load(content, max_pages=max_pages)
        except EmptyPDFTextError:
            if self.ocr is None:
                raise
            try:
                return self.ocr.load(content, max_pages=max_pages)
            except PDFParserUnavailableError as error:
                raise EmptyPDFTextError("PDF has no extractable text") from error


def build_cv_pdf_loader(settings) -> PDFTextLoader:
    """Docling for the text layer; Gemini OCR for a scanned PDF when enabled and keyed."""
    key = settings.embedding_api_key.get_secret_value() if settings.embedding_api_key else ""
    ocr = (
        GeminiOCRPDFTextLoader(
            key,
            settings.cv_ocr_model,
            timeout_seconds=settings.cv_timeout_seconds,
            settings=settings,
        )
        if settings.cv_ocr_enabled and key
        else None
    )
    return OCRFallbackPDFTextLoader(DoclingPDFTextLoader(), ocr)


def validate_cv_pdf(content: bytes, *, filename: str, content_type: str, max_bytes: int) -> None:
    if not filename.lower().endswith(".pdf") or content_type != "application/pdf":
        raise CVPDFError("Only PDF uploads are accepted")
    if not content or not content.startswith(b"%PDF-"):
        raise CVPDFError("PDF file is empty or invalid")
    if len(content) > max_bytes:
        raise CVPDFError("PDF exceeds the configured size limit")
