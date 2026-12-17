
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from pathlib import Path


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"

EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"


# --------------------------------------------------
# Initialize LangChain components
# --------------------------------------------------

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)

vector_store = Chroma(
    collection_name="pdf_documents",
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings
)

llm = ChatOllama(
    model=CHAT_MODEL,
    temperature=0
)

print("LangChain components initialized!")


# --------------------------------------------------
# Define LangGraph state
# --------------------------------------------------

class RAGState(TypedDict):
    question: str
    context: str
    sources: list
    answer: str


# --------------------------------------------------
# Node 1: Retrieve relevant documents
# --------------------------------------------------

def retrieve_documents(state: RAGState):

    print("\nExecuting Node 1: Document Retrieval")

    documents = vector_store.similarity_search(
        state["question"],
        k=3
    )

    context_parts = []
    sources = []

    for document in documents:

        filename = document.metadata.get("filename")
        page_number = document.metadata.get("page_number")

        context_parts.append(
            f"Source: {filename}, Page: {page_number}\n"
            f"{document.page_content}"
        )

        sources.append({
            "filename": filename,
            "page_number": page_number
        })

    context = "\n\n".join(context_parts)

    print("Retrieved documents:", len(documents))

    return {
        "context": context,
        "sources": sources
    }


# --------------------------------------------------
# Node 2: Generate answer
# --------------------------------------------------

def generate_answer(state: RAGState):

    print("\nExecuting Node 2: Answer Generation")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a helpful AI assistant.

            Answer the question using the provided PDF context.

            Rules:
            1. Use the PDF context when it is relevant.
            2. Do not invent information.
            3. If the answer is not present in the context,
               clearly mention that.
            4. Give a clear and understandable answer.

            PDF Context:
            {context}
            """
        ),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": state["context"] or "No relevant PDF context found.",
        "question": state["question"]
    })

    return {
        "answer": answer
    }


# --------------------------------------------------
# Build LangGraph workflow
# --------------------------------------------------

workflow = StateGraph(RAGState)

workflow.add_node(
    "retrieve",
    retrieve_documents
)

workflow.add_node(
    "generate",
    generate_answer
)

workflow.add_edge(
    START,
    "retrieve"
)

workflow.add_edge(
    "retrieve",
    "generate"
)

workflow.add_edge(
    "generate",
    END
)

rag_graph = workflow.compile()

print("LangGraph workflow compiled successfully!")


# --------------------------------------------------
# Test the workflow
# --------------------------------------------------

if __name__ == "__main__":

    question = (
        "What is RAG and why use it instead of fine-tuning?"
    )

    result = rag_graph.invoke({
        "question": question,
        "context": "",
        "sources": [],
        "answer": ""
    })

    print("\n--------------------------------")
    print("FINAL AI ANSWER")
    print("--------------------------------")

    print(result["answer"])

    print("\n--------------------------------")
    print("RETRIEVED SOURCES")
    print("--------------------------------")

    for source in result["sources"]:
        print(source)
