# src/ingestion.py
import os
import json
from typing import List
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# --- Configuration ---
CHROMA_PATH = "chroma_db"
DATA_FILE_PATH = os.path.join("data", "books_chunked.jsonl")

# --- Embedding Helper ---
def get_embeddings():
    """Load HuggingFace embedding model for document embeddings."""
    model_name = "sentence-transformers/all-mpnet-base-v2"
    model_kwargs = {"device": "cpu"}  # Change to 'cuda' if GPU is available
    encode_kwargs = {"normalize_embeddings": True}
    print(f"Loading embedding model: {model_name}...")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

# --- Load Documents ---
def load_documents() -> List[Document]:
    """Load documents from JSONL file with rich metadata."""
    all_docs = []
    if not os.path.exists(DATA_FILE_PATH):
        print(f"ERROR: Data file not found at {DATA_FILE_PATH}")
        return []

    with open(DATA_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line)
                doc = Document(
                    page_content=data.get("text", ""),
                    metadata={
                        "book_title": data.get("book_title", "Unknown Title"),
                        "chapter": data.get("chapter", "Unknown Chapter"),
                        "source": DATA_FILE_PATH
                    }
                )
                all_docs.append(doc)
            except json.JSONDecodeError:
                continue
    print(f"Loaded {len(all_docs)} documents.")
    return all_docs

# --- Vector DB Creation ---
def create_vector_db():
    """One-time creation of Chroma vector DB from documents and embeddings."""
    documents = load_documents()
    if not documents:
        print("ERROR: No documents to index.")
        return None

    embeddings = get_embeddings()
    db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print(f"Chroma DB saved at {CHROMA_PATH}")
    return db

# --- Retriever Wrapper ---
def retrieve_docs(retriever, query: str):
    """
    Safely retrieve documents from LangChain retriever.
    Handles API differences across versions.
    """
    try:
        return retriever.get_relevant_documents(query)
    except AttributeError:
        # fallback for newer/older LangChain
        return retriever._get_relevant_documents(query, run_manager=None)

# --- Vector-only Search ---
def vector_search(query: str, k: int = 4) -> List[Document]:
    """
    Retrieve top-k relevant documents from Chroma using embeddings.

    Args:
        query (str): User query string.
        k (int): Number of top documents to retrieve.

    Returns:
        List[Document]: Retrieved documents with metadata.
    """
    print("Loading Chroma DB...")
    embeddings = get_embeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    retriever = db.as_retriever(search_kwargs={"k": k})
    retrieved_docs = retrieve_docs(retriever, query)
    print(f"Retrieved {len(retrieved_docs)} documents for query.")
    return retrieved_docs

# --- Hierarchical Retrieval ---
def hierarchical_retrieval(query: str, top_chapters: int = 3, top_paragraphs: int = 2) -> List[str]:
    """
    Retrieve top paragraphs from top chapters using vector retrieval.

    Args:
        query (str): User query string.
        top_chapters (int): Number of top documents to retrieve.
        top_paragraphs (int): Number of paragraphs per document to return.

    Returns:
        List[str]: Ranked paragraphs containing query keywords.
    """
    top_docs = vector_search(query, k=top_chapters)
    paragraphs = []
    for doc in top_docs:
        paras = [p for p in doc.page_content.split("\n\n") if p.strip()]
        # Simple keyword presence ranking
        paras_sorted = sorted(paras, key=lambda p: query.lower() in p.lower(), reverse=True)
        paragraphs.extend(paras_sorted[:top_paragraphs])
    return paragraphs



