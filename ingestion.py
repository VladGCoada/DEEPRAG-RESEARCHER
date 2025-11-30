import os
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from typing import List
import json
from pandas import json_normalize # New import for JSONL handling

# --- Configuration ---
CHROMA_PATH = "chroma_db"
# We now point to the specific file
DATA_FILE_PATH = os.path.join("data", "books_chunked.jsonl") 

def get_embeddings():
    """Initializes and returns the HuggingFace embedding function."""
    model_name = "sentence-transformers/all-mpnet-base-v2"
    # Setting device to 'cpu' as before
    model_kwargs = {'device': 'cpu'} 
    encode_kwargs = {'normalize_embeddings': True}
    
    print(f"Loading embedding model: {model_name}...")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

def load_documents() -> List[Document]:
    """Loads documents from a single JSONL file."""
    all_documents = []
    
    if not os.path.exists(DATA_FILE_PATH):
        print(f"ERROR: Data file not found at {DATA_FILE_PATH}")
        return []

    print(f"Loading documents from {DATA_FILE_PATH}...")
    
    with open(DATA_FILE_PATH, 'r', encoding='utf-8') as f:
        # We read each line as a separate JSON object (JSON Lines format)
        for line in f:
            try:
                data = json.loads(line)
                
                # IMPORTANT: Adjust these keys if your JSON structure is different
                # e.g., if your text key is 'chunk_text' or 'content'
                text_content = data.get('text', '') 
                
                # Metadata is key for advanced RAG
                metadata = {
                    "book_title": data.get('book_title', 'Unknown Title'),
                    "chapter": data.get('chapter', 'Unknown Chapter'),
                    "source": DATA_FILE_PATH
                }

                doc = Document(page_content=text_content, metadata=metadata)
                all_documents.append(doc)
            except json.JSONDecodeError as e:
                print(f"Error decoding JSON line: {e}")
                continue
    
    print(f"Loaded {len(all_documents)} documents with rich metadata.")
    return all_documents

def create_vector_db():
    """Loads documents, creates embeddings, and saves the Chroma DB."""
    documents = load_documents()
    
    if not documents:
        print("\n--- ERROR: Cannot create DB. Document list is empty. ---")
        return

    embeddings = get_embeddings()
    
    # Save the DB to the chroma_db folder (persistence)
    db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print(f"\n--- SUCCESS: ChromaDB saved to {CHROMA_PATH} ---")
    return db

if __name__ == "__main__":
    create_vector_db()