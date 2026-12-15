import socket
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import functions  # noqa: E402


def public_dns(*_args, **_kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("example.com/article", "https://example.com/article"),
        (" https://example.com?q=rag#section ", "https://example.com/?q=rag"),
    ],
)
def test_validate_url_normalizes_valid_public_urls(monkeypatch, raw_url, expected):
    monkeypatch.setattr(functions.socket, "getaddrinfo", public_dns)
    assert functions.validate_url(raw_url) == expected


@pytest.mark.parametrize(
    "raw_url",
    ["", "ftp://example.com", "file:///tmp/secret", "https://user:pass@example.com", "https://example.com:bad-port"],
)
def test_validate_url_rejects_unsupported_or_unsafe_forms(raw_url):
    with pytest.raises(functions.UrlValidationError):
        functions.validate_url(raw_url)


def test_validate_url_rejects_private_addresses(monkeypatch):
    monkeypatch.setattr(
        functions.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))],
    )
    with pytest.raises(functions.UrlValidationError, match="Private"):
        functions.validate_url("http://localhost:8000")


def test_split_documents_preserves_source_metadata():
    source = Document(page_content="RAG " * 600, metadata={"source": "https://example.com"})
    chunks = functions.split_documents([source], functions.RAGSettings(chunk_size=100, chunk_overlap=20))
    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "https://example.com" for chunk in chunks)
    assert all(len(chunk.page_content) <= 100 for chunk in chunks)


def test_service_requires_ingestion_before_a_question():
    with pytest.raises(ValueError, match="Load a webpage"):
        functions.WebpageRAGService().ask("What is this page about?")


class FakeResponse:
    def __init__(self, content, content_type="text/html; charset=utf-8"):
        self.content = content
        self.headers = {"Content-Type": content_type}
        self.url = "https://example.com/article"
        self.is_redirect = False
        self.closed = False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size):
        for index in range(0, len(self.content), chunk_size):
            yield self.content[index:index + chunk_size]

    def close(self):
        self.closed = True


def test_load_webpage_extracts_visible_text_and_metadata(monkeypatch):
    response = FakeResponse(
        b"<html><head><title>RAG guide</title><script>ignore()</script></head>"
        b"<body><nav>Menu</nav><main>Useful RAG content</main><footer>Footer</footer></body></html>"
    )
    monkeypatch.setattr(functions, "validate_url", lambda _url: "https://example.com/article")
    monkeypatch.setattr(functions, "_request", lambda *_args: response)

    document = functions.load_webpage("example.com")[0]

    assert document.metadata == {"source": "https://example.com/article", "title": "RAG guide"}
    assert "Useful RAG content" in document.page_content
    assert "ignore" not in document.page_content
    assert "Menu" not in document.page_content
    assert response.closed


def test_load_webpage_rejects_non_html_content(monkeypatch):
    monkeypatch.setattr(functions, "validate_url", lambda _url: "https://example.com/file.pdf")
    monkeypatch.setattr(functions, "_request", lambda *_args: FakeResponse(b"data", "application/pdf"))

    with pytest.raises(functions.WebpageLoadError, match="Only HTML"):
        functions.load_webpage("example.com/file.pdf")


def test_load_webpage_rejects_pages_over_the_size_limit(monkeypatch):
    monkeypatch.setattr(functions, "validate_url", lambda _url: "https://example.com/large")
    monkeypatch.setattr(functions, "_request", lambda *_args: FakeResponse(b"x" * 11))

    with pytest.raises(functions.WebpageLoadError, match="too large"):
        functions.load_webpage("example.com/large", functions.RAGSettings(max_page_bytes=10))


def test_service_clear_removes_the_loaded_page_and_chain():
    service = functions.WebpageRAGService()
    service.documents = [Document(page_content="content")]
    service._rag_chain = object()

    service.clear()

    assert service.documents == []
    with pytest.raises(ValueError, match="Load a webpage"):
        service.ask("A question")
