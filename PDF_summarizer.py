"""
LangChain-powered document summarizer + QA (functional version).

1. Load documents from various sources (PDF, website URLs, ArXiv, text files, CSV, JSON), chunk them, and store embeddings in FAISS.
2. Run both global summaries and targeted questions using ConversationalRetrievalChain.
3. Designed for reuse from Streamlit or CLI utilities.
"""


from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Literal

# from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    WebBaseLoader,
    ArxivLoader,
    TextLoader,
    CSVLoader,
    JSONLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Load environment variables from .env (OPENAI_API_KEY, etc.)
# load_dotenv()


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_MODEL = os.getenv("OPENAI_MODEL_NAME", "gpt-4o")


SourceType = Literal["pdf", "website", "arxiv", "text", "csv", "json"]


def load_pdf_documents(pdf_path: Path) -> List[Document]:
    """Load documents from a PDF file."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    loader = PyPDFLoader(str(pdf_path))
    return loader.load()


def load_website_documents(url: str) -> List[Document]:
    """Load documents from a website URL."""
    loader = WebBaseLoader(url)
    return loader.load()


def load_arxiv_documents(arxiv_id: str) -> List[Document]:
    """Load documents from an ArXiv paper ID (e.g., '2303.08774' or 'arxiv:2303.08774')."""
    # Remove 'arxiv:' prefix if present
    arxiv_id = arxiv_id.replace("arxiv:", "").replace("arXiv:", "").strip()
    loader = ArxivLoader(query=arxiv_id, load_max_docs=1)
    return loader.load()


def load_text_documents(text_path: Path) -> List[Document]:
    """Load documents from a text file."""
    if not text_path.exists():
        raise FileNotFoundError(f"Text file not found: {text_path}")
    loader = TextLoader(str(text_path), encoding="utf-8")
    return loader.load()


def load_csv_documents(csv_path: Path) -> List[Document]:
    """Load documents from a CSV file."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    loader = CSVLoader(str(csv_path), encoding="utf-8")
    return loader.load()


def load_json_documents(json_path: Path, jq_schema: str = ".") -> List[Document]:
    """Load documents from a JSON file.
    
    Args:
        json_path: Path to the JSON file
        jq_schema: jq schema to extract text from JSON (default: "." extracts all content)
                   Examples: ".text" for a text field, ".[].content" for array of objects with content field
    """
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    loader = JSONLoader(
        file_path=str(json_path),
        jq_schema=jq_schema,
        text_content=False,
    )
    return loader.load()


def load_documents(
    source_type: SourceType,
    source: str | Path,
    jq_schema: str = ".",
) -> List[Document]:
    """Unified function to load documents from various sources.
    
    Args:
        source_type: Type of source ('pdf', 'website', 'arxiv', 'text', 'csv', 'json')
        source: Path to file (for pdf/text/csv/json) or URL/ID (for website/arxiv)
        jq_schema: jq schema for JSON files (default: "." extracts all content)
    
    Returns:
        List of Document objects
    """
    if source_type == "pdf":
        return load_pdf_documents(Path(source))
    elif source_type == "website":
        return load_website_documents(str(source))
    elif source_type == "arxiv":
        return load_arxiv_documents(str(source))
    elif source_type == "text":
        return load_text_documents(Path(source))
    elif source_type == "csv":
        return load_csv_documents(Path(source))
    elif source_type == "json":
        return load_json_documents(Path(source), jq_schema=jq_schema)
    else:
        raise ValueError(f"Unknown source type: {source_type}")


def split_documents(
    docs: Iterable[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    # Ensure we materialize the iterable into a list before splitting
    return splitter.split_documents(list(docs))


def build_vector_store(
    documents: List[Document],
    *,
    index_name: str | None = None,
    persist_dir: Path | str | None = None,
    force_rebuild: bool = False,
) -> FAISS:
    """Create an in-memory FAISS vector store from the given documents.

    Extra parameters are accepted for compatibility with the Streamlit app and
    CLI, but this implementation always builds a fresh in-memory index.
    """
    embeddings = OpenAIEmbeddings()
    return FAISS.from_documents(documents, embeddings)


def get_retriever(
    vector_store: FAISS,
    top_k: int = 4,
):
    return vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": top_k}
    )


def build_prompt() -> ChatPromptTemplate:
    """Prompt that includes conversation history so the chat feels continuous."""
    return ChatPromptTemplate.from_template(
        """You are a helpful assistant answering questions about the provided document(s).

Conversation so far:
{history}

Answer the following question based only on the provided context.
<context>
{context}
</context>

Question: {question}"""
    )


def get_chain(
    retriever,
    model_name: str = DEFAULT_MODEL,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    llm = ChatOpenAI(model_name=model_name, temperature=temperature)
    prompt = build_prompt()
    doc_chain = create_stuff_documents_chain(llm, prompt)
    return {"doc_chain": doc_chain, "retriever": retriever}


def summarize_document(chain_ctx: Dict[str, Any], source_type: SourceType = "pdf") -> str:
    """Generate a summary of the loaded documents."""
    source_name = {
        "pdf": "PDF",
        "website": "website",
        "arxiv": "ArXiv paper",
        "text": "document",
        "csv": "CSV file",
        "json": "JSON file",
    }.get(source_type, "document")
    
    summary_question = (
        f"Provide a concise executive summary of this {source_name}. "
        "Highlight key sections, major concepts, and noteworthy insights."
    )
    retriever = chain_ctx["retriever"]
    docs = retriever._get_relevant_documents(summary_question, run_manager=None)
    doc_chain = chain_ctx["doc_chain"]
    # No prior chat when generating an initial summary
    return doc_chain.invoke(
        {"context": docs, "question": summary_question, "history": ""}
    )


# Alias for backward compatibility
def summarize_pdf(chain_ctx: Dict[str, Any]) -> str:
    return summarize_document(chain_ctx, source_type="pdf")


def ask_question(
    chain_ctx: Dict[str, Any],
    question: str,
    chat_history: List[Tuple[str, str]],
) -> Tuple[str, List[Document]]:
    if not question.strip():
        raise ValueError("Question must be non-empty.")

    # Build a simple transcript from previous turns so the model sees the chat history
    history_text = "\n".join(
        [f"User: {q}\nAssistant: {a}" for q, a in chat_history]
    )

    retriever = chain_ctx["retriever"]
    docs = retriever._get_relevant_documents(question, run_manager=None)
    answer = chain_ctx["doc_chain"].invoke(
        {"context": docs, "question": question, "history": history_text}
    )
    chat_history.append((question, answer))
    return answer, docs


def main() -> None:
    pdf_path = Path(os.environ.get("PDF_PATH", "sample.pdf"))
    docs = load_pdf_documents(pdf_path)
    chunks = split_documents(docs)
    store = build_vector_store(chunks, index_name=pdf_path.stem, force_rebuild=False)
    retriever = get_retriever(store)
    chain = get_chain(retriever)

    print("\n=== PDF SUMMARY ===")
    print(summarize_pdf(chain))

    chat_history: List[Tuple[str, str]] = []
    print("\n=== INTERACTIVE QA (type 'exit' to quit) ===")
    while True:
        try:
            query = input("\nAsk about the PDF: ").strip()
            if query.lower() in {"exit", "quit"}:
                break
            if not query:
                continue
            answer, sources = ask_question(chain, query, chat_history)
            formatted_sources = "\n".join(
                f"- p.{doc.metadata.get('page', 'N/A')}: {doc.metadata.get('source')}"
                for doc in sources
            )
            print(f"\n{answer}\n\nSources:\n{formatted_sources}")
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()

