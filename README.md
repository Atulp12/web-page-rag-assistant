# Web Page RAG Assistant

A Retrieval-Augmented Generation (RAG) app that answers questions from one public webpage. It uses Ollama embeddings with Qdrant hybrid vector search and Streamlit. Groq is the default answer model; Ollama is also available for local answers.

## Flow

`URL validation → HTML extraction → chunking → embeddings → Qdrant hybrid or Chroma dense retrieval → Groq or Ollama answer`

The vector store is created once when a page is loaded and reused for questions in that browser session. Loading a replacement page swaps out the old index; clearing the page removes the active index. Qdrant collections are isolated per app session so cleanup cannot remove another session's page. Both chat model variants share the same retriever, prompt, context formatting, and response shape.

Select the answer provider with `RAGSettings(chat_provider="groq")` (default) or `RAGSettings(chat_provider="ollama")`. Groq uses `chat_model_cloud`; Ollama uses `chat_model`.

Select the vector store with `RAGSettings(vector_store_provider="qdrant")` (default) or `RAGSettings(vector_store_provider="chroma")`. Qdrant uses dense Ollama embeddings plus FastEmbed sparse embeddings; Chroma uses dense Ollama embeddings.

## Safeguards

- Supports only `http` and `https` URLs.
- Rejects credential-bearing URLs and local, private, or reserved network addresses.
- Re-validates redirect targets, limits redirects, sets a request timeout, accepts HTML only, and limits downloaded page size.
- Shows retrieved source passages alongside the generated answer.

## Run locally

1. Start Ollama and make the embedding model available: `ollama pull nomic-embed-text`.
2. Start Qdrant locally at `http://localhost:6333` when using the default `qdrant` vector store. Chroma runs in memory and does not need a separate service.
3. For default Groq answers, set `GROQ_API_KEY`. To use local answers, configure `chat_provider="ollama"` and pull the configured chat model (default: `ollama pull llama3.2:1b`).
4. Install dependencies from the repository root: `pip install -r requirement.txt`.
5. From this directory, start the app: `streamlit run app.py`.

## Tests

Run `pytest tests -q` from this directory. Tests cover URL validation, webpage extraction, chunking, provider selection, shared prompt construction, and service behavior.
