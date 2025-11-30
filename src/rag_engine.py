# src/rag_engine.py
import os
from dotenv import load_dotenv
from typing import Optional

from src.ingestion import vector_search, create_vector_db
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load Groq API key from .env or environment
load_dotenv()

def get_answer(query: str, k_chunks: Optional[int] = 4) -> str:
    """
    RAG pipeline using vector retrieval + Groq LLM.
    Retrieves top-k chunks, builds context prompt, then uses Groq to answer.
    """

    # 1. Ensure vector DB exists
    if not os.path.exists("chroma_db"):
        print("Chroma DB not found. Creating vector database...")
        create_vector_db()

    # 2. Vector retrieval
    docs = vector_search(query, k=k_chunks)
    if not docs:
        return "No relevant documents found."

    # 3. Build context text
    context_text = "\n\n".join([doc.page_content for doc in docs])

    # 4. Build prompt
    prompt_template = """You are a senior researcher analyzing a library of books.
Use the following retrieved context to answer the question thoroughly and concisely.
Cite book title and chapter number (from metadata) in your answer, e.g., (Source: Book Title, Chapter X).
If the answer is not present, clearly state: "I do not find this information in the source texts."

Context:
{context}

Question: {question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(prompt_template)

    # 5. Init Groq LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",  # or any Groq‑supported model
        temperature=0.0,
        # you can add other parameters (max_tokens, reasoning_format, etc.)
    )

    # 6. Build and invoke chain
    # Since ChatGroq follows LangChain's chat model interface,
    # we treat prompt + LLM + output parser as a normal pipeline.
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"question": query, "context": context_text})

if __name__ == "__main__":
    test_query = "What is the main theme of chapter 3 in the first book?"
    print("Query:", test_query)
    try:
        answer = get_answer(test_query, k_chunks=4)
        print("\n--- RAG Response ---")
        print(answer)
        print("-------------------")
    except Exception as e:
        print("Error during RAG with Groq:", e)






