# test_rag.py
import os
from dotenv import load_dotenv
from src.rag_engine import get_answer
from src.ingestion import load_documents, vector_search, hierarchical_retrieval

# Load environment variables (Groq API key, etc.)
load_dotenv()

def main():
    print("\n=== RAG Pipeline Test ===\n")
    
    # 1️⃣ Load documents
    docs = load_documents()
    print(f"Total documents loaded: {len(docs)}\n")

    if docs:
        print("Sample document metadata:")
        for doc in docs[:2]:
            print(doc.metadata)
        print("\n")
    
    # 2️⃣ Vector search test
    query = "Describe the main theme of chapter 3 in the first book."
    print(f"Vector search test for query:\n{query}\n")
    retrieved_docs = vector_search(query, k=3)
    for i, doc in enumerate(retrieved_docs):
        print(f"Doc {i+1} metadata: {doc.metadata}")
        print(f"Content snippet: {doc.page_content[:150]}...\n")
    
    # 3️⃣ Hierarchical retrieval test
    print("Hierarchical retrieval test (paragraph-level):")
    top_paragraphs = hierarchical_retrieval(query, top_chapters=2, top_paragraphs=2)
    for i, para in enumerate(top_paragraphs):
        print(f"Paragraph {i+1}: {para[:150]}...\n")
    
    # 4️⃣ RAG answer generation
    print("Generating answer using RAG LLM...")
    try:
        answer = get_answer(query, k_chunks=4)
        print("\n--- RAG Response ---")
        print(answer)
        print("--------------------\n")
    except Exception as e:
        print(f"RAG generation failed: {e}")

if __name__ == "__main__":
    main()
