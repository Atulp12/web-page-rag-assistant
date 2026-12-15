"""Backend services for the Web Page RAG Assistant.

This module contains no Streamlit code, so it can later be reused by FastAPI.
"""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlparse, urlunparse

import requests
from bs4 import BeautifulSoup
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class UrlValidationError(ValueError):
    """A URL is unsafe or unsupported for ingestion."""


class WebpageLoadError(RuntimeError):
    """A webpage cannot be fetched or has no usable text."""


@dataclass(frozen=True)
class RAGSettings:
    chunk_size: int = 1000
    chunk_overlap: int = 100
    retrieved_documents: int = 3
    request_timeout_seconds: int = 15
    max_page_bytes: int = 2_000_000
    embedding_model: str = "nomic-embed-text"
    chat_model: str = "llama3.2:1b"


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
    return splitter.split_documents(list(documents))


def create_vector_store(chunks: list[Document], settings: RAGSettings | None = None) -> Chroma:
    if not chunks:
        raise ValueError("Cannot create a vector store without document chunks.")
    settings = settings or RAGSettings()
    embeddings = OllamaEmbeddings(model=settings.embedding_model)
    # In-memory DB prevents documents from prior pages accumulating as duplicates.
    return Chroma.from_documents(documents=chunks, embedding=embeddings)


def build_rag_chain(vector_store: Chroma, settings: RAGSettings | None = None):
    settings = settings or RAGSettings()
    retriever = vector_store.as_retriever(search_kwargs={"k": settings.retrieved_documents})
    prompt = ChatPromptTemplate.from_template(
        """You are a webpage Q&A assistant. Answer only from the provided context.
            If it does not contain the answer, say: "I don't know based on this webpage."

            Context: {context}
            Question: {input}"""
    )
    chain = create_stuff_documents_chain(llm=ChatOllama(model=settings.chat_model), prompt=prompt)
    return create_retrieval_chain(retriever, chain)


class WebpageRAGService:
    """Stateful, per-page backend service for the UI or a future API."""
    def __init__(self, settings: RAGSettings | None = None):
        self.settings = settings or RAGSettings()
        self.documents: list[Document] = []
        self._rag_chain = None

    def ingest(self, url: str) -> list[Document]:
        self.documents = load_webpage(url, self.settings)
        self._rag_chain = build_rag_chain(
            create_vector_store(split_documents(self.documents, self.settings), self.settings), self.settings
        )
        return self.documents

    def clear(self) -> None:
        """Discard the loaded page and its in-memory vector store."""
        self.documents = []
        self._rag_chain = None

    def ask(self, question: str) -> dict:
        if self._rag_chain is None:
            raise ValueError("Load a webpage before asking a question.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Please enter a question.")
        return self._rag_chain.invoke({"input": question.strip()})
