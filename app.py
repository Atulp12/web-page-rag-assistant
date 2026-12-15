import streamlit as st
from dotenv import load_dotenv
from html import escape

from functions import UrlValidationError, WebpageLoadError, WebpageRAGService

load_dotenv()

st.set_page_config(page_title="Web Page RAG Assistant", page_icon="R", layout="centered")
st.markdown(
    """
    <style>
      .block-container {max-width: 900px; padding-top: 3.5rem; padding-bottom: 3rem;}
      .hero {padding: 1.75rem 1.9rem; border: 1px solid #313a57; border-radius: 18px;
             background: linear-gradient(135deg, #111827, #1e293b); margin-bottom: 1.5rem;}
      .eyebrow {color: #8b9cf7; font-size: 0.8rem; font-weight: 700; letter-spacing: .08em; margin: 0;}
      .hero h1 {color: #f8fafc; font-size: 2.1rem; margin: .35rem 0 .45rem;}
      .hero p {color: #cbd5e1; margin: 0;}
      .status-card {padding: .85rem 1rem; border-radius: 10px; background: #ecfdf5;
                    color: #065f46; border: 1px solid #a7f3d0; margin-bottom: 1rem;}
    </style>
    <div class="hero">
      <p class="eyebrow">LOCAL RAG PLAYGROUND</p>
      <h1>Ask your webpage</h1>
      <p>Load a public article, then get answers grounded only in that page.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "rag_service" not in st.session_state:
    st.session_state.rag_service = WebpageRAGService()
service = st.session_state.rag_service

st.subheader("1. Load a source", divider="gray")
url_column, load_column, clear_column = st.columns([6, 2, 2], vertical_alignment="bottom")
with url_column:
    url = st.text_input("Webpage URL", placeholder="https://example.com/article", label_visibility="collapsed")
with load_column:
    load_clicked = st.button("Load page", type="primary", use_container_width=True)
with clear_column:
    clear_clicked = st.button("Clear page", use_container_width=True, disabled=not service.documents)

if clear_clicked:
    service.clear()
    st.rerun()

if load_clicked:
    try:
        with st.spinner("Loading, chunking, and indexing the webpage..."):
            documents = service.ingest(url)
        st.success("Webpage is ready for questions.")
        st.markdown(
            f'<div class="status-card"><strong>Loaded:</strong> {escape(documents[0].metadata["title"])}</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Extracted text preview"):
            st.write(documents[0].page_content[:2000])
    except (UrlValidationError, WebpageLoadError, ValueError) as error:
        st.error(str(error))
    except Exception:
        st.error("The RAG pipeline could not start. Check that Ollama and the required models are running.")

st.subheader("2. Ask a question", divider="gray")
question = st.text_area(
    "Question",
    placeholder="What are the main ideas on this page?",
    height=100,
    disabled=not service.documents,
)

if st.button("Get answer", type="primary", disabled=not service.documents):
    try:
        with st.spinner("Searching the webpage..."):
            response = service.ask(question)
        st.subheader("Answer")
        st.write(response["answer"])
        sources = response.get("context", [])
        if sources:
            with st.expander("Retrieved sources"):
                for index, source in enumerate(sources, start=1):
                    st.markdown(f"**Source {index}:** {source.metadata.get('title', 'Webpage')}")
                    st.caption(source.page_content[:500])
    except ValueError as error:
        st.warning(str(error))
    except Exception:
        st.error("The question could not be answered. Check the local Ollama service and models.")

if not service.documents:
    st.info("Start by loading a public webpage. The app will create a temporary index for this session.")

st.caption("Built with LangChain, Ollama, Chroma, and Streamlit. Source passages are shown with every answer.")
