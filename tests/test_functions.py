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


@pytest.mark.parametrize("provider", ["qdrant", "chroma"])
def test_create_vector_store_selects_configured_backend(monkeypatch, provider):
    calls = []
    builder_name = f"create_{provider}_vector_store"
    monkeypatch.setattr(
        functions,
        builder_name,
        lambda chunks, settings, **kwargs: calls.append((chunks, settings, kwargs)) or "store",
    )
    chunks = [Document(page_content="chunk")]
    settings = functions.RAGSettings(vector_store_provider=provider)

    result = functions.create_vector_store(chunks, settings)

    assert result == "store"
    expected_kwargs = {"collection_name": "web_page_rag"} if provider == "qdrant" else {}
    assert calls == [(chunks, settings, expected_kwargs)]


def test_create_vector_store_defaults_to_qdrant(monkeypatch):
    monkeypatch.setattr(
        functions, "create_qdrant_vector_store", lambda chunks, settings, collection_name: collection_name
    )

    assert functions.create_vector_store([Document(page_content="chunk")]) == "web_page_rag"


def test_create_vector_store_rejects_unknown_backend():
    with pytest.raises(ValueError, match="vector_store_provider"):
        functions.create_vector_store(
            [Document(page_content="chunk")],
            functions.RAGSettings(vector_store_provider="unknown"),
        )


@pytest.mark.parametrize("builder_name", ["create_qdrant_vector_store", "create_chroma_vector_store"])
def test_vector_store_builders_reject_empty_chunks(builder_name):
    with pytest.raises(ValueError, match="without document chunks"):
        getattr(functions, builder_name)([])


def test_create_qdrant_vector_store_uses_dense_and_sparse_embeddings(monkeypatch):
    calls = {}

    class FakeEmbeddings:
        def __init__(self, **kwargs):
            calls["dense_model"] = kwargs["model"]

    class FakeSparseEmbeddings:
        def __init__(self, **kwargs):
            calls["sparse_model"] = kwargs["model_name"]

    monkeypatch.setattr(functions, "OllamaEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(functions, "FastEmbedSparse", FakeSparseEmbeddings)
    monkeypatch.setattr(
        functions.QdrantVectorStore,
        "from_documents",
        lambda **kwargs: calls.update(kwargs) or "qdrant-store",
    )
    chunks = [Document(page_content="chunk")]
    settings = functions.RAGSettings(embedding_model="test-embeddings")

    result = functions.create_qdrant_vector_store(chunks, settings)

    assert result == "qdrant-store"
    assert calls["dense_model"] == "test-embeddings"
    assert calls["sparse_model"] == "Qdrant/bm25"
    assert calls["documents"] == chunks
    assert calls["retrieval_mode"] == functions.RetrievalMode.HYBRID


def test_create_chroma_vector_store_uses_dense_embeddings(monkeypatch):
    calls = {}

    class FakeEmbeddings:
        def __init__(self, **kwargs):
            calls["model"] = kwargs["model"]

    monkeypatch.setattr(functions, "OllamaEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(
        functions.Chroma,
        "from_documents",
        lambda **kwargs: calls.update(kwargs) or "chroma-store",
    )
    chunks = [Document(page_content="chunk")]
    settings = functions.RAGSettings(embedding_model="test-embeddings")

    result = functions.create_chroma_vector_store(chunks, settings)

    assert result == "chroma-store"
    assert calls["model"] == "test-embeddings"
    assert calls["documents"] == chunks
    assert "sparse_embedding" not in calls


@pytest.mark.parametrize(
    ("provider", "model_class", "model_name"),
    [
        ("groq", "ChatGroq", "chat_model_cloud"),
        ("ollama", "ChatOllama", "chat_model"),
    ],
)
def test_build_rag_chain_selects_configured_provider(monkeypatch, provider, model_class, model_name):
    calls = {}

    class FakeVectorStore:
        def as_retriever(self, search_kwargs):
            calls["search_kwargs"] = search_kwargs
            return "retriever"

    class FakeModel:
        def __init__(self, **kwargs):
            calls["model_kwargs"] = kwargs

    monkeypatch.setattr(functions, model_class, FakeModel)
    monkeypatch.setattr(
        functions,
        "create_stuff_documents_chain",
        lambda llm, prompt: calls.update(llm=llm, prompt=prompt) or "answer_chain",
    )
    monkeypatch.setattr(
        functions,
        "create_retrieval_chain",
        lambda retriever, answer_chain: (retriever, answer_chain),
    )
    settings = functions.RAGSettings(chat_provider=provider, retrieved_documents=3)

    result = functions.build_rag_chain(FakeVectorStore(), settings=settings)

    assert result == ("retriever", "answer_chain")
    assert calls["search_kwargs"] == {"k": 3}
    assert calls["model_kwargs"]["model"] == getattr(settings, model_name)
    assert "{context}" in calls["prompt"].messages[0].prompt.template
    assert "{input}" in calls["prompt"].messages[0].prompt.template


def test_build_rag_chain_defaults_to_groq(monkeypatch):
    called = []
    monkeypatch.setattr(functions, "build_groq_rag_chain", lambda store, settings: called.append("groq"))

    result = functions.build_rag_chain(object())

    assert called == ["groq"]
    assert result is None


def test_build_rag_chain_rejects_unknown_provider():
    with pytest.raises(ValueError, match="chat_provider"):
        functions.build_rag_chain(object(), settings=functions.RAGSettings(chat_provider="unknown"))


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


def test_service_clear_removes_the_loaded_page_and_chain(monkeypatch):
    service = functions.WebpageRAGService()
    service.documents = [Document(page_content="content")]
    service._rag_chain = object()
    service._qdrant_collection_name = "web_page_rag_session"
    deleted = []
    monkeypatch.setattr(functions, "delete_qdrant_collection", deleted.append)

    service.clear()

    assert service.documents == []
    assert deleted == ["web_page_rag_session"]
    assert service._qdrant_collection_name is None
    with pytest.raises(ValueError, match="Load a webpage"):
        service.ask("A question")


def test_service_replaces_previous_qdrant_collection(monkeypatch):
    service = functions.WebpageRAGService()
    monkeypatch.setattr(
        functions,
        "load_webpage",
        lambda url, _settings: [Document(page_content=url, metadata={"source": url})],
    )
    monkeypatch.setattr(functions, "split_documents", lambda documents, _settings: documents)
    collection_names = []
    monkeypatch.setattr(
        functions,
        "create_vector_store",
        lambda chunks, _settings, collection_name: collection_names.append(collection_name) or object(),
    )
    monkeypatch.setattr(functions, "build_rag_chain", lambda store, _settings: store)
    deleted = []
    monkeypatch.setattr(functions, "delete_qdrant_collection", deleted.append)

    service.ingest("first-url")
    first_collection_name = service._qdrant_collection_name
    service.ingest("second-url")

    assert first_collection_name in collection_names
    assert service._qdrant_collection_name in collection_names
    assert service._qdrant_collection_name != first_collection_name
    assert deleted == [first_collection_name]
    assert service.documents[0].page_content == "second-url"
