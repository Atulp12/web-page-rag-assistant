"""Backend services for the Web Page RAG Assistant.
"""
from __future__ import annotations

import hashlib
import ipaddress
import socket
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlparse, urlunparse
from uuid import uuid4

import requests
from bs4 import BeautifulSoup
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore,FastEmbedSparse,RetrievalMode
from qdrant_client import QdrantClient


class UrlValidationError(ValueError):
    """A URL is unsafe or unsupported for ingestion."""


class WebpageLoadError(RuntimeError):
    """A webpage cannot be fetched or has no usable text."""


@dataclass(frozen=True)
class RAGSettings:
    chunk_size: int = 1000
    chunk_overlap: int = 100
    retrieved_documents: int = 5
    request_timeout_seconds: int = 15
    max_page_bytes: int = 2_000_000
    embedding_model: str = "nomic-embed-text"
    chat_model: str = "llama3.2:1b"
    chat_model_cloud: str = "qwen/qwen3.8-27b"
    chat_provider: str = "groq"
    vector_store_provider: str = "qdrant"


def validate_url(raw_url: str) -> str:
    """Normalize a public HTTP(S) URL or raise ``UrlValidationError``."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise UrlValidationError("Please enter a URL.")
    candidate = raw_url.strip()
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"}:
        raise UrlValidationError("Only http and https URLs are supported.")
    if not parsed.hostname:
        raise UrlValidationError("Enter a complete URL with a hostname.")
    if parsed.username or parsed.password:
        raise UrlValidationError("URLs containing credentials are not allowed.")
    try:
        port = parsed.port
    except ValueError as error:
        raise UrlValidationError("The URL contains an invalid port.") from error
    if port is not None and not 1 <= port <= 65535:
        raise UrlValidationError("The URL contains an invalid port.")
    _ensure_public_host(parsed.hostname)
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path or "/", "", parsed.query, ""))


def _ensure_public_host(hostname: str) -> None:
    """Reject loopback, private, link-local, and unresolved hosts."""
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(hostname, None)}
    except socket.gaierror as error:
        raise UrlValidationError("The hostname could not be resolved.") from error
    for address in addresses:
        if not ipaddress.ip_address(address).is_global:
            raise UrlValidationError("Private, local, or reserved network addresses are not allowed.")


def load_webpage(raw_url: str, settings: RAGSettings | None = None) -> list[Document]:
    """Fetch a bounded HTML page and convert visible text to a document."""
    settings = settings or RAGSettings()
    url = validate_url(raw_url)
    response = _request(url, settings)
    redirects = 0
    while response.is_redirect:
        redirects += 1
        if redirects > 5 or not response.headers.get("Location"):
            response.close()
            raise WebpageLoadError("The webpage redirected too many times.")
        next_url = requests.compat.urljoin(response.url, response.headers["Location"])
        response.close()
        url = validate_url(next_url)  # validates every redirect target too
        response = _request(url, settings)
    try:
        response.raise_for_status()
        if "html" not in response.headers.get("Content-Type", "").lower():
            raise WebpageLoadError("Only HTML webpages can be loaded.")
        parts: list[bytes] = []
        total_bytes = 0
        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > settings.max_page_bytes:
                raise WebpageLoadError("The webpage is too large to process.")
            parts.append(chunk)
        content = b"".join(parts)
    except requests.RequestException as error:
        raise WebpageLoadError("The webpage returned an error response.") from error
    finally:
        response.close()
    soup = BeautifulSoup(content, "html.parser")
    for element in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        element.decompose()
    text = " ".join(soup.stripped_strings)
    if not text:
        raise WebpageLoadError("No readable text was found on this webpage.")
    title = soup.title.get_text(strip=True) if soup.title else "Untitled webpage"
    return [Document(page_content=text, metadata={"source": url, "title": title})]


def _request(url: str, settings: RAGSettings):
    try:
        return requests.get(url, timeout=settings.request_timeout_seconds,
                            headers={"User-Agent": "WebPageRAGAssistant/1.0"},
                            allow_redirects=False, stream=True)
    except requests.RequestException as error:
        raise WebpageLoadError("The webpage could not be reached.") from error


def split_documents(documents: Iterable[Document], settings: RAGSettings | None = None) -> list[Document]:
    settings = settings or RAGSettings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    chunks = splitter.split_documents(list(documents))
    for index, chunk in enumerate(chunks):
        identity = f"{chunk.metadata.get('source', '')}\0{index}\0{chunk.page_content}"
        chunk.metadata["chunk_id"] = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return chunks


def create_qdrant_vector_store(
    chunks: list[Document],
    settings: RAGSettings | None = None,
    collection_name: str = "web_page_rag",
) -> QdrantVectorStore:
    """Create the default hybrid dense and sparse Qdrant index."""
    if not chunks:
        raise ValueError("Cannot create a vector store without document chunks.")
    settings = settings or RAGSettings()
    dense_embeddings = OllamaEmbeddings(model=settings.embedding_model)
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    return QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        url="http://localhost:6333",
        collection_name=collection_name,
        retrieval_mode=RetrievalMode.HYBRID,
    )


def create_chroma_vector_store(
    chunks: list[Document],
    settings: RAGSettings | None = None,
    collection_name: str | None = None,
) -> Chroma:
    """Create an in-memory Chroma index with Ollama dense embeddings."""
    if not chunks:
        raise ValueError("Cannot create a vector store without document chunks.")
    settings = settings or RAGSettings()
    embeddings = OllamaEmbeddings(model=settings.embedding_model)
    return Chroma.from_documents(documents=chunks, embedding=embeddings)


def create_vector_store(
    chunks: list[Document],
    settings: RAGSettings | None = None,
    collection_name: str | None = None,
):
    """Select the configured vector store; Qdrant remains the default."""
    settings = settings or RAGSettings()
    builders = {
        "qdrant": create_qdrant_vector_store,
        "chroma": create_chroma_vector_store,
    }
    try:
        builder = builders[settings.vector_store_provider.lower()]
    except (AttributeError, KeyError) as error:
        raise ValueError("vector_store_provider must be 'qdrant' or 'chroma'.") from error
    if settings.vector_store_provider.lower() == "qdrant":
        return builder(chunks, settings, collection_name=collection_name or "web_page_rag")
    return builder(chunks, settings)


def delete_qdrant_collection(collection_name: str) -> None:
    """Delete one app-owned Qdrant collection if it still exists."""
    client = QdrantClient(url="http://localhost:6333", check_compatibility=False)
    try:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
    finally:
        client.close()


def _build_rag_chain(vector_store, llm, settings: RAGSettings):
    """Build the shared retrieval and prompt flow with the selected chat model."""
    retriever = vector_store.as_retriever(search_kwargs={"k": settings.retrieved_documents})
    prompt = ChatPromptTemplate.from_template(
        """You are a webpage Q&A assistant.

        Answer using the provided context.
        If the answer is not present in the context, say:
        "The loaded webpage does not contain information about this."

        Context: {context}
        Question: {input}"""
    )
    answer_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    return create_retrieval_chain(retriever, answer_chain)


def build_groq_rag_chain(vector_store, settings: RAGSettings | None = None):
    """Build the default cloud-backed RAG answer chain."""
    settings = settings or RAGSettings()
    llm = ChatGroq(model=settings.chat_model_cloud, temperature=0, max_retries=2)
    return _build_rag_chain(vector_store, llm, settings)


def build_ollama_rag_chain(vector_store, settings: RAGSettings | None = None):
    """Build the local Ollama RAG answer chain."""
    settings = settings or RAGSettings()
    llm = ChatOllama(model=settings.chat_model, temperature=0)
    return _build_rag_chain(vector_store, llm, settings)


def build_rag_chain(vector_store, settings: RAGSettings | None = None):
    """Select a chat model while keeping the same retrieval and answer behavior."""
    settings = settings or RAGSettings()
    builders = {
        "groq": build_groq_rag_chain,
        "ollama": build_ollama_rag_chain,
    }
    try:
        builder = builders[settings.chat_provider.lower()]
    except (AttributeError, KeyError) as error:
        raise ValueError("chat_provider must be 'groq' or 'ollama'.") from error
    return builder(vector_store, settings)


class WebpageRAGService:
    """Stateful, per-page backend service for the UI"""
    def __init__(self, settings: RAGSettings | None = None):
        self.settings = settings or RAGSettings()
        self.documents: list[Document] = []
        self._rag_chain = None
        self._qdrant_collection_name: str | None = None

    def ingest(self, url: str) -> list[Document]:
        documents = load_webpage(url, self.settings)
        chunks = split_documents(documents, self.settings)
        next_collection_name = (
            f"web_page_rag_{uuid4().hex}"
            if self.settings.vector_store_provider.lower() == "qdrant"
            else None
        )
        try:
            vector_store = create_vector_store(chunks, self.settings, next_collection_name)
            next_chain = build_rag_chain(vector_store, self.settings)
        except Exception:
            if next_collection_name:
                delete_qdrant_collection(next_collection_name)
            raise

        previous_collection_name = self._qdrant_collection_name
        if previous_collection_name:
            try:
                delete_qdrant_collection(previous_collection_name)
            except Exception:
                if next_collection_name:
                    delete_qdrant_collection(next_collection_name)
                raise

        self.documents = documents
        self._rag_chain = next_chain
        self._qdrant_collection_name = next_collection_name
        return self.documents

    def clear(self) -> None:
        """Discard the loaded page and its in-memory vector store."""
        if self._qdrant_collection_name:
            delete_qdrant_collection(self._qdrant_collection_name)
        self.documents = []
        self._rag_chain = None
        self._qdrant_collection_name = None

    def ask(self, question: str) -> dict:
        if self._rag_chain is None:
            raise ValueError("Load a webpage before asking a question.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Please enter a question.")
        return self._rag_chain.invoke({"input": question.strip()})
