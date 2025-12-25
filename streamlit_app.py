from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Tuple

import streamlit as st

from PDF_summarizer import (
    ask_question,
    build_vector_store,
    get_chain,
    get_retriever,
    load_documents,
    split_documents,
    summarize_document,
    SourceType,
)


def _set_api_key(key: str) -> None:
    if key:
        os.environ["OPENAI_API_KEY"] = key.strip()


def _init_session_state() -> None:
    defaults = {
        "vector_store": None,
        "chain": None,
        "chat_history": [],
        "summary": "",
        "tmp_dir": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _cleanup_tmp_dir() -> None:
    tmp_dir = st.session_state.get("tmp_dir")
    if tmp_dir and Path(tmp_dir).exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    st.session_state["tmp_dir"] = None


def process_document(
    source_type: SourceType,
    source: str | bytes | Path,
    filename: str | None = None,
    chunk_size: int = 1000,
    overlap: int = 150,
):
    """Process documents from various sources."""
    _cleanup_tmp_dir()
    tmp_dir = tempfile.mkdtemp(prefix="doc_rag_")
    st.session_state["tmp_dir"] = tmp_dir

    # Handle file-based sources (PDF, text, CSV, JSON)
    if source_type in ["pdf", "text", "csv", "json"]:
        if isinstance(source, bytes):
            if not filename:
                filename = f"document.{source_type}"
            file_path = Path(tmp_dir) / filename
            file_path.write_bytes(source)
            source = file_path
        else:
            source = Path(source)

    # Load documents based on source type
    loading_messages = {
        "pdf": "Loading and indexing PDF...",
        "website": "Loading and indexing website...",
        "arxiv": "Loading and indexing ArXiv paper...",
        "text": "Loading and indexing text file...",
        "csv": "Loading and indexing CSV file...",
        "json": "Loading and indexing JSON file...",
    }
    
    with st.spinner(loading_messages.get(source_type, "Loading and indexing document...")):
        documents = load_documents(source_type, source)
        chunks = split_documents(
            documents, chunk_size=chunk_size, chunk_overlap=overlap
        )
        
        # Generate index name
        if source_type in ["pdf", "text", "csv", "json"]:
            index_name = Path(source).stem
        elif source_type == "website":
            index_name = str(source).replace("https://", "").replace("http://", "").replace("/", "_")[:50]
        elif source_type == "arxiv":
            index_name = f"arxiv_{str(source).replace('arxiv:', '').replace('arXiv:', '').strip()}"
        else:
            index_name = "document"
        
        store = build_vector_store(
            chunks,
            index_name=index_name,
            persist_dir=Path(tmp_dir),
            force_rebuild=True,
        )
        retriever = get_retriever(store, top_k=4)
        chain = get_chain(retriever)
        summary = summarize_document(chain, source_type=source_type)

    st.session_state["vector_store"] = store
    st.session_state["chain"] = chain
    st.session_state["chat_history"] = []
    st.session_state["summary"] = summary


def main() -> None:
    st.set_page_config(page_title="Document RAG Summarizer", layout="wide")
    st.title("📄 Document Summarizer & QA (LangChain + FAISS + OpenAI)")
    _init_session_state()

    with st.sidebar:
        st.subheader("Configuration")
        api_key = st.text_input("OpenAI API Key", type="password")
        _set_api_key(api_key or os.getenv("OPENAI_API_KEY", ""))

        st.subheader("Source Type")
        source_type = st.selectbox(
            "Select document source type",
            options=["pdf", "website", "arxiv", "text", "csv", "json"],
            format_func=lambda x: {
                "pdf": "📄 PDF File",
                "website": "🌐 Website URL",
                "arxiv": "📚 ArXiv Paper",
                "text": "📝 Text File",
                "csv": "📊 CSV File",
                "json": "📋 JSON File",
            }[x],
        )

        # Show appropriate input based on source type
        uploaded_file = None
        website_url = None
        arxiv_id = None
        text_file = None
        csv_file = None
        json_file = None

        if source_type == "pdf":
            uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
        elif source_type == "website":
            website_url = st.text_input("Enter Website URL", placeholder="https://example.com")
        elif source_type == "arxiv":
            arxiv_id = st.text_input(
                "Enter ArXiv Paper ID",
                placeholder="2303.08774 or arxiv:2303.08774",
            )
        elif source_type == "text":
            text_file = st.file_uploader("Upload Text File", type=["txt", "md"])
        elif source_type == "csv":
            csv_file = st.file_uploader("Upload CSV File", type=["csv"])
        elif source_type == "json":
            json_file = st.file_uploader("Upload JSON File", type=["json"])
            st.caption("💡 Tip: For complex JSON structures, the loader extracts all content by default.")

        if st.button("Process Document", use_container_width=True, type="primary"):
            if not os.getenv("OPENAI_API_KEY"):
                st.warning("Please provide a valid OpenAI API key.")
            elif source_type == "pdf" and not uploaded_file:
                st.warning("Please upload a PDF file.")
            elif source_type == "website" and not website_url:
                st.warning("Please enter a website URL.")
            elif source_type == "arxiv" and not arxiv_id:
                st.warning("Please enter an ArXiv paper ID.")
            elif source_type == "text" and not text_file:
                st.warning("Please upload a text file.")
            elif source_type == "csv" and not csv_file:
                st.warning("Please upload a CSV file.")
            elif source_type == "json" and not json_file:
                st.warning("Please upload a JSON file.")
            else:
                try:
                    if source_type == "pdf":
                        process_document(
                            source_type,
                            uploaded_file.getvalue(),
                            uploaded_file.name,
                        )
                    elif source_type == "website":
                        process_document(source_type, website_url)
                    elif source_type == "arxiv":
                        process_document(source_type, arxiv_id)
                    elif source_type == "text":
                        process_document(
                            source_type,
                            text_file.getvalue(),
                            text_file.name,
                        )
                    elif source_type == "csv":
                        process_document(
                            source_type,
                            csv_file.getvalue(),
                            csv_file.name,
                        )
                    elif source_type == "json":
                        process_document(
                            source_type,
                            json_file.getvalue(),
                            json_file.name,
                        )
                except Exception as e:
                    st.error(f"Error processing document: {str(e)}")

    if st.session_state["summary"]:
        st.success("Document indexed successfully!")
        st.markdown("### Chat about the Document")

        # Render previous turns like a chat
        chat_history: List[Tuple[str, str]] = st.session_state["chat_history"]
        for q, a in chat_history:
            with st.chat_message("user"):
                st.write(q)
            with st.chat_message("assistant"):
                st.write(a)

        # Chat-style input at the bottom
        user_input = st.chat_input("Ask a question about the document")
        if user_input:
            with st.chat_message("user"):
                st.write(user_input)

            with st.spinner("Thinking..."):
                chain = st.session_state["chain"]
                answer, sources = ask_question(chain, user_input, chat_history)
                # chat_history is mutated inside ask_question; persist it back
                st.session_state["chat_history"] = chat_history

            with st.chat_message("assistant"):
                st.write(answer)
                # if sources:
                #     st.markdown("#### Sources")
                #     for doc in sources:
                #         st.caption(
                #             f"- p.{doc.metadata.get('page', 'N/A')} | "
                #             f"{Path(doc.metadata.get('source', '')).name}"
                #         )


if __name__ == "__main__":
    main()

