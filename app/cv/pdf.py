from typing import Protocol

# A text layer shorter than this (e.g. only a name stamped on a scanned page) counts as no text.
MIN_TEXT_CHARS = 50


class CVPDFError(ValueError):
    pass


class EmptyPDFTextError(CVPDFError):
    """The PDF parsed fine but has no text layer, e.g. a scanned CV."""


class PDFTextLoader(Protocol):
    def load(self, content: bytes, *, max_pages: int) -> str: ...


def _open_pdf(content: bytes):
    import pypdfium2

    try:
        return pypdfium2.PdfDocument(content)
    except Exception as error:
        raise CVPDFError("PDF is invalid or unreadable") from error


def page_count(content: bytes) -> int:
    document = _open_pdf(content)
    try:
        return len(document)
    finally:
        document.close()


class PdfiumTextLoader:
    """Read the PDF's own text layer with pdfium: no model, no network, about 0 s."""

    def load(self, content: bytes, *, max_pages: int) -> str:
        document = _open_pdf(content)
        try:
            if len(document) > max_pages:
                raise CVPDFError("PDF exceeds the page limit")
            pages = []
            for page in document:
                textpage = page.get_textpage()
                pages.append(textpage.get_text_range())
                textpage.close()
                page.close()
        except CVPDFError:
            raise
        except Exception as error:
            raise CVPDFError("PDF is invalid or unreadable") from error
        finally:
            document.close()
        # pdfium ends lines with CRLF and pads with NUL; evidence checks need plain text.
        text = "\n\n".join(pages).replace("\r\n", "\n").replace("\x00", "").strip()
        if len("".join(text.split())) < MIN_TEXT_CHARS:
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

    def load(self, content: bytes, *, max_pages: int) -> str:
        if page_count(content) > max_pages:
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
            return self.ocr.load(content, max_pages=max_pages)


def build_cv_pdf_loader(settings) -> PDFTextLoader:
    """pdfium for the text layer; Gemini OCR for a scanned PDF when enabled and keyed."""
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
    return OCRFallbackPDFTextLoader(PdfiumTextLoader(), ocr)


def validate_cv_pdf(content: bytes, *, filename: str, content_type: str, max_bytes: int) -> None:
    if not filename.lower().endswith(".pdf") or content_type != "application/pdf":
        raise CVPDFError("Only PDF uploads are accepted")
    if not content or not content.startswith(b"%PDF-"):
        raise CVPDFError("PDF file is empty or invalid")
    if len(content) > max_bytes:
        raise CVPDFError("PDF exceeds the configured size limit")
