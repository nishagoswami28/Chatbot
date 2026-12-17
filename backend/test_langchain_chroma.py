
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from pathlib import Path

# Existing ChromaDB directory
BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"

# Existing embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Connect to existing collection
vector_store = Chroma(
    collection_name="pdf_documents",
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings
)

print("LangChain connected to ChromaDB!")

# Check existing document count
print("Total documents:", vector_store._collection.count())

# Test semantic search
results = vector_store.similarity_search(
    "What is artificial intelligence?",
    k=3
)

print("\nRetrieved Documents:\n")

for index, document in enumerate(results, start=1):
    print(f"\nDocument {index}")
    print("Content:", document.page_content)
    print("Metadata:", document.metadata)
