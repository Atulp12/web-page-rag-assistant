# Web Page RAG Assistant

A local Retrieval-Augmented Generation (RAG) app that answers questions from a single public webpage. It uses Ollama for embeddings and generation, Chroma for vector search, and Streamlit for the current interface.

## Flow

`URL validation → HTML extraction → chunking → embeddings → in-memory Chroma retrieval → Ollama answer`

The vector store is created once when a page is loaded and reused for all questions in that browser session. This avoids re-indexing and duplicate persisted documents on every question.

## Safeguards

- Supports only `http` and `https` URLs.
- Rejects credential-bearing URLs and local, private, or reserved network addresses.
- Re-validates redirect targets, limits redirects, sets a request timeout, accepts HTML only, and limits downloaded page size.
- Shows the retrieved source passages alongside the generated answer.

## Run locally

1. Start Ollama and make the required models available:
   `ollama pull llama3.2:1b` and `ollama pull nomic-embed-text`.
2. Install project dependencies: `pip install -r requirement.txt`.
3. Start the app from this directory: `streamlit run app.py`.

## Tests

Run `pytest tests -q` from this directory. The test suite covers URL normalisation/rejection, private-address blocking, chunk metadata, and the requirement to load a page before asking a question.
