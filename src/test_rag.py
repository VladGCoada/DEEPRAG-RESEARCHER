from src.rag_engine import get_answer

# Ask a specific question from your 60 books
response = get_answer("What is the main theme of chapter 3 in the first book?")
print("RAG Response:", response)