
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal, TypedDict
from pathlib import Path

import chromadb
import ollama

from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

from langgraph.graph import StateGraph, START, END
import re
from rank_bm25 import BM25Okapi


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(title="AI Chatbot API")


# --------------------------------------------------
# CORS configuration
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Directories and model configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

CHROMA_DIR = BASE_DIR / "chroma_db"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

CHAT_MODEL = "llama3.2:3b"
EMBEDDING_MODEL = "nomic-embed-text"

SIMILARITY_THRESHOLD = 0.60


# --------------------------------------------------
# Chat request models
# --------------------------------------------------

class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryMessage] = Field(default_factory=list)


# --------------------------------------------------
# LangGraph State
# --------------------------------------------------

class RAGState(TypedDict):
    question: str
    original_question: str
    context: str
    sources: list
    retrieved_chunks_details: list
    answer: str
    relevance: str
    chat_history: list
    retry_count: int
    query_attempts: list


# --------------------------------------------------
# ChromaDB configuration
# --------------------------------------------------

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

collection = chroma_client.get_or_create_collection(
    name="pdf_documents",
    metadata={"hnsw:space": "cosine"}
)

print("ChromaDB connected successfully!")
print("Existing embeddings:", collection.count())


def keyword_search(question: str, top_k: int = 3):
    """
    Search PDF chunks using BM25 keyword matching.
    """

    # Get all stored documents from ChromaDB
    stored_data = collection.get(
        include=["documents", "metadatas"]
    )

    documents = stored_data.get("documents", [])
    metadatas = stored_data.get("metadatas", [])

    if not documents:
        print("No documents available for keyword search.")
        return []

    # Tokenize documents
    tokenized_documents = [
        re.findall(r"\b\w+\b", document.lower())
        for document in documents
    ]

    # Create BM25 index
    bm25 = BM25Okapi(tokenized_documents)

    # Tokenize user question
    tokenized_question = re.findall(
        r"\b\w+\b",
        question.lower()
    )

    # Calculate keyword relevance scores
    scores = bm25.get_scores(tokenized_question)

    # Sort results by score, highest first
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    results = []

    for index in ranked_indices:
        score = float(scores[index])

        if score <= 0:
            continue

        results.append({
            "text": documents[index],
            "filename": metadatas[index].get("filename"),
            "page_number": metadatas[index].get("page_number"),
            "keyword_score": round(score, 4)
        })

        if len(results) >= top_k:
            break

    print("\nBM25 Keyword Search Results")

    for result in results:
        print("--------------------------------")
        print("Filename:", result["filename"])
        print("Page:", result["page_number"])
        print("Keyword Score:", result["keyword_score"])

    return results

# --------------------------------------------------
# LangChain configuration
# --------------------------------------------------

langchain_embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)

langchain_vector_store = Chroma(
    client=chroma_client,
    collection_name="pdf_documents",
    embedding_function=langchain_embeddings
)

retriever = langchain_vector_store.as_retriever(
    search_kwargs={"k": 3}
)

print("LangChain connected to ChromaDB successfully!")


# --------------------------------------------------
# LangChain LLM configuration
# --------------------------------------------------

llm = ChatOllama(
    model=CHAT_MODEL,
    temperature=0
)

print("LangChain ChatOllama initialized successfully!")


# --------------------------------------------------
# PDF Upload API
# --------------------------------------------------

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    original_filename = file.filename.replace("\\", "/")
    original_filename = Path(original_filename).name

    if not original_filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    content = await file.read()

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="PDF size must be less than 10 MB."
        )

    file_path = UPLOAD_DIR / original_filename
    file_path.write_bytes(content)

    print("PDF saved successfully!")
    print("Original filename:", original_filename)
    print("Saved location:", file_path.resolve())

    return {
        "message": "PDF uploaded successfully!",
        "filename": original_filename
    }


# --------------------------------------------------
# Generate Embeddings and Store in ChromaDB
# --------------------------------------------------

def store_embeddings(filename: str, chunks: list):

    if not chunks:
        return 0

    try:

        documents = [
            chunk["text"]
            for chunk in chunks
        ]

        ids = [
            f"{filename}__chunk_{chunk['chunk_id']}"
            for chunk in chunks
        ]

        metadatas = [
            {
                "filename": filename,
                "page_number": chunk["page_number"],
                "chunk_id": chunk["chunk_id"]
            }
            for chunk in chunks
        ]

        embedding_response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=documents
        )

        embeddings = embedding_response.embeddings

        if len(embeddings) != len(documents):
            raise ValueError(
                "Number of embeddings does not match number of chunks."
            )

        # Remove previous embeddings for this PDF
        collection.delete(
            where={"filename": filename}
        )

        # Store updated embeddings
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

        print("Embeddings generated:", len(embeddings))
        print("Embeddings stored successfully!")

        return len(embeddings)

    except Exception as error:

        print("Embedding error:", str(error))
        raise


# --------------------------------------------------
# PDF Extraction and Chunking API
# --------------------------------------------------

@app.post("/extract-pdf")
async def extract_pdf(filename: str):

    filename = filename.strip()

    if (
        not filename
        or Path(filename).name != filename
        or not filename.lower().endswith(".pdf")
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF filename."
        )

    file_path = UPLOAD_DIR / filename

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="PDF file not found. Please upload the PDF first."
        )

    try:

        reader = PdfReader(str(file_path))

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )

        extracted_pages = []
        chunks = []

        for page_number, page in enumerate(reader.pages, start=1):

            page_text = page.extract_text() or ""

            if not page_text.strip():
                continue

            extracted_pages.append(
                f"--- Page {page_number} ---\n{page_text}"
            )

            page_chunks = text_splitter.split_text(page_text)

            for chunk in page_chunks:

                chunks.append({
                    "chunk_id": len(chunks) + 1,
                    "page_number": page_number,
                    "text": chunk
                })

        embeddings_stored = store_embeddings(
            filename,
            chunks
        )

        return {
            "message": "PDF extraction, chunking and embedding completed successfully!",
            "filename": filename,
            "total_pages": len(reader.pages),
            "total_chunks": len(chunks),
            "embeddings_stored": embeddings_stored,
            "extracted_text": "\n\n".join(extracted_pages),
            "chunks": chunks
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(error)}"
        )


# --------------------------------------------------
# LangChain Semantic Retrieval with Similarity Scores
# --------------------------------------------------

def retrieve_relevant_chunks(question: str, top_k: int = 3):

    try:

        total_documents = collection.count()

        if total_documents == 0:
            print("No documents available in ChromaDB.")
            return []

        print("\nExecuting Semantic Search")
        print("Search query:", question)

        results = langchain_vector_store.similarity_search_with_relevance_scores(
            question,
            k=min(top_k, total_documents)
        )

        retrieved_chunks = []

        for document, score in results:

            chunk_data = {
                "text": document.page_content,
                "filename": document.metadata.get("filename"),
                "page_number": document.metadata.get("page_number"),
                "similarity_score": round(float(score), 4)
            }

            retrieved_chunks.append(chunk_data)

            print("--------------------------------")
            print("Filename:", chunk_data["filename"])
            print("Page:", chunk_data["page_number"])
            print("Similarity Score:", chunk_data["similarity_score"])

        print("--------------------------------")
        print("Total retrieved chunks:", len(retrieved_chunks))

        return retrieved_chunks

    except Exception as error:

        print("Semantic retrieval error:", str(error))
        raise

# --------------------------------------------------
# Hybrid Search: Vector Search + BM25 Keyword Search
# --------------------------------------------------

def hybrid_search(question: str, top_k: int = 3):

    print("\nExecuting Hybrid Search")
    print("Search query:", question)

    # 1. Get semantic vector-search results
    vector_results = retrieve_relevant_chunks(
        question,
        top_k=top_k * 2
    )

    # 2. Get BM25 keyword-search results
    keyword_results = keyword_search(
        question,
        top_k=top_k * 2
    )

    combined_results = {}

    # 3. Add vector-search results
    for rank, chunk in enumerate(vector_results, start=1):

        key = (
            chunk["filename"],
            chunk["page_number"],
            chunk["text"]
        )

        if key not in combined_results:
            combined_results[key] = {
                "text": chunk["text"],
                "filename": chunk["filename"],
                "page_number": chunk["page_number"],
                "similarity_score": 0.0,
                "keyword_score": 0.0,
                "hybrid_score": 0.0
            }

        combined_results[key]["similarity_score"] = (
            chunk["similarity_score"]
        )

        # Reciprocal Rank Fusion
        combined_results[key]["hybrid_score"] += (
            1 / (60 + rank)
        )

    # 4. Add BM25 keyword-search results
    for rank, chunk in enumerate(keyword_results, start=1):

        key = (
            chunk["filename"],
            chunk["page_number"],
            chunk["text"]
        )

        if key not in combined_results:
            combined_results[key] = {
                "text": chunk["text"],
                "filename": chunk["filename"],
                "page_number": chunk["page_number"],
                "similarity_score": 0.0,
                "keyword_score": 0.0,
                "hybrid_score": 0.0
            }

        combined_results[key]["keyword_score"] = (
            chunk["keyword_score"]
        )

        # Reciprocal Rank Fusion
        combined_results[key]["hybrid_score"] += (
            1 / (60 + rank)
        )

    # 5. Keep results supported by either search method
    relevant_results = [
        result
        for result in combined_results.values()
        if (
            result["similarity_score"] >= SIMILARITY_THRESHOLD
            or result["keyword_score"] > 0
        )
    ]

    # 6. Sort by combined ranking score
    ranked_results = sorted(
        relevant_results,
        key=lambda result: result["hybrid_score"],
        reverse=True
    )

    final_results = ranked_results[:top_k]

    print("\nHybrid Search Results")

    for result in final_results:
        print("--------------------------------")
        print("Filename:", result["filename"])
        print("Page:", result["page_number"])
        print("Vector Score:", result["similarity_score"])
        print("Keyword Score:", result["keyword_score"])
        print("Hybrid Score:", round(result["hybrid_score"], 6))

    print("--------------------------------")
    print("Total hybrid results:", len(final_results))

    return final_results

# --------------------------------------------------
# LangGraph Node: Understand User Query
# --------------------------------------------------

def understand_query(state: RAGState):

    print("\nExecuting Query Understanding Node")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an expert search query optimizer.

            Convert the user's latest question into a standalone
            search query using the conversation history.

            This application is a PDF-based AI assistant.
            In this application, RAG means Retrieval-Augmented
            Generation.

            Important rules:

            1. Resolve words like it, they, this and that using
               conversation history.
            2. Preserve the user's original intent.
            3. Use relevant technical keywords.
            4. If the question is already clear, keep its meaning.
            5. Never change the topic of the question.
            6. Never interpret RAG as Resource Allocation Graph.
            7. Do not invent expansions for acronyms.
            8. Return only the rewritten search query.
            9. Do not answer the question.
            """
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        (
            "human",
            """
            Original question: {original_question}

            Return the standalone search query.
            """
        )
    ])

    chain = prompt | llm | StrOutputParser()

    rewritten_question = chain.invoke({
        "original_question": state["original_question"],
        "chat_history": state["chat_history"]
    })

    rewritten_question = rewritten_question.strip()

    if not rewritten_question:
        rewritten_question = state["original_question"]

    print("Original question:", state["original_question"])
    print("Search query:", rewritten_question)

    return {
        "question": rewritten_question
    }


# --------------------------------------------------
# LangGraph Node: Retrieve Documents
# --------------------------------------------------


# --------------------------------------------------
# LangGraph Node: Retrieve Documents using Hybrid Search
# --------------------------------------------------

def retrieve_documents(state: RAGState):

    print("\nExecuting Hybrid Document Retrieval Node")

    current_question = state["question"]

    print("Searching with query:", current_question)

    # Perform combined vector and keyword search
    relevant_chunks = hybrid_search(
        current_question,
        top_k=3
    )

    context_parts = []
    sources = []
    retrieved_chunks_details = []

    for chunk in relevant_chunks:

        context_parts.append(
            f"Source: {chunk['filename']}, "
            f"Page: {chunk['page_number']}\n"
            f"{chunk['text']}"
        )

        sources.append({
            "filename": chunk["filename"],
            "page_number": chunk["page_number"]
        })

        retrieved_chunks_details.append({
            "filename": chunk["filename"],
            "page_number": chunk["page_number"],
            "similarity_score": chunk["similarity_score"],
            "keyword_score": chunk["keyword_score"],
            "hybrid_score": round(chunk["hybrid_score"], 6),
            "text": chunk["text"]
        })

    context = "\n\n".join(context_parts)

    # Record every retrieval query
    query_attempts = state.get(
        "query_attempts", []
    ).copy()

    query_attempts.append(current_question)

    print("Accepted hybrid-search chunks:", len(retrieved_chunks_details))
    print("Total query attempts:", len(query_attempts))

    return {
        "context": context,
        "sources": sources,
        "retrieved_chunks_details": retrieved_chunks_details,
        "query_attempts": query_attempts
    }

# --------------------------------------------------
# LangGraph Node: Check Document Relevance
# --------------------------------------------------

def check_relevance(state: RAGState):

    print("\nExecuting Relevance Checking Node")

    if not state["context"].strip():

        print("No relevant context available.")

        return {
            "relevance": "not_relevant"
        }

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a document relevance evaluator.

            Check whether the provided PDF context contains
            useful information to answer the question.

            Return ONLY one word:

            relevant
            or
            not_relevant

            Do not provide explanations.
            """
        ),
        (
            "human",
            """
            Question: {question}

            Context: {context}
            """
        )
    ])

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "question": state["question"],
        "context": state["context"]
    })

    relevance = result.strip().lower()

    if "not_relevant" in relevance:
        relevance = "not_relevant"

    elif "relevant" in relevance:
        relevance = "relevant"

    else:
        relevance = "not_relevant"

    print("Relevance result:", relevance)

    return {
        "relevance": relevance
    }


# --------------------------------------------------
# LangGraph Node: Query Rewriting
# --------------------------------------------------

def rewrite_query(state: RAGState):

    print("\nExecuting Query Rewriting Node")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an expert search query optimizer.

            Rewrite the user's question into a clear,
            standalone search query suitable for searching
            PDF documents.

            This application is a PDF-based AI assistant.
            In this application, RAG means Retrieval-Augmented
            Generation.

            Rules:

            1. Understand the conversation history.
            2. Resolve unclear references using previous messages.
            3. Preserve the original meaning.
            4. Use important technical keywords.
            5. Never change the topic of the question.
            6. Never interpret RAG as Resource Allocation Graph.
            7. Do not invent expansions for acronyms.
            8. Return only the rewritten question.
            9. Do not answer the question.
            """
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        (
            "human",
            """
            Original user question: {original_question}

            Current search query: {question}

            Return an improved standalone search query.
            """
        )
    ])

    chain = prompt | llm | StrOutputParser()

    rewritten_question = chain.invoke({
        "original_question": state["original_question"],
        "question": state["question"],
        "chat_history": state["chat_history"]
    })

    rewritten_question = rewritten_question.strip()

    if not rewritten_question:
        rewritten_question = state["question"]

    print("Original question:", state["original_question"])
    print("Rewritten question:", rewritten_question)

    return {
        "question": rewritten_question,
        "retry_count": state["retry_count"] + 1
    }


# --------------------------------------------------
# Conditional Routing
# --------------------------------------------------

def route_after_relevance(
    state: RAGState
) -> Literal["generate", "rewrite", "fallback"]:

    if state["relevance"] == "relevant":
        return "generate"

    if state["retry_count"] < 2:
        return "rewrite"

    return "fallback"


# --------------------------------------------------
# LangGraph Node: Generate Answer
# --------------------------------------------------

def generate_answer(state: RAGState):

    print("\nExecuting Answer Generation Node")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a helpful AI assistant.

            Answer the user's original question using
            the provided PDF context.

            Rules:

            1. Prioritize information from the PDF.
            2. Do not invent facts not supported by the PDF.
            3. If the answer is not available in the PDF,
               clearly say so.
            4. Give clear and understandable answers.
            5. Mention the source filename and page number
               when relevant.
            6. Answer the original question, not just the
               rewritten search query.

            PDF CONTEXT:

            {context}
            """
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        (
            "human",
            """
            Original user question: {original_question}

            Search query used: {question}

            Answer the original user question.
            """
        )
    ])

    rag_chain = prompt | llm | StrOutputParser()

    answer = rag_chain.invoke({
        "context": state["context"],
        "chat_history": state["chat_history"],
        "original_question": state["original_question"],
        "question": state["question"]
    })

    return {
        "answer": answer
    }


# --------------------------------------------------
# LangGraph Fallback Node
# --------------------------------------------------

def fallback_answer(state: RAGState):

    print("\nNo relevant documents found.")

    return {
        "answer": (
            "I couldn't find relevant information in the "
            "uploaded PDF to answer your question. "
            "Please upload a relevant document or ask another question."
        )
    }


# --------------------------------------------------
# Build LangGraph RAG Workflow
# --------------------------------------------------

workflow = StateGraph(RAGState)

# Register nodes
workflow.add_node("understand_query", understand_query)
workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("check_relevance", check_relevance)
workflow.add_node("rewrite", rewrite_query)
workflow.add_node("generate", generate_answer)
workflow.add_node("fallback", fallback_answer)

# First understand the user's question
workflow.add_edge(START, "understand_query")

# Retrieve documents using the understood query
workflow.add_edge("understand_query", "retrieve")

# Check document relevance
workflow.add_edge("retrieve", "check_relevance")

# Conditional routing
workflow.add_conditional_edges(
    "check_relevance",
    route_after_relevance,
    {
        "generate": "generate",
        "rewrite": "rewrite",
        "fallback": "fallback"
    }
)

# Retry retrieval after rewriting
workflow.add_edge("rewrite", "retrieve")

# End workflow
workflow.add_edge("generate", END)
workflow.add_edge("fallback", END)

# Compile graph
rag_graph = workflow.compile()

print("LangGraph RAG workflow with Query Understanding compiled successfully!")


# --------------------------------------------------
# LangGraph RAG Chat API
# --------------------------------------------------

@app.post("/chat")
def chat(request: ChatRequest):

    try:

        # Convert conversation history
        chat_history = []

        for item in request.history:

            if item.role == "user":

                chat_history.append(
                    HumanMessage(content=item.content)
                )

            elif item.role == "assistant":

                chat_history.append(
                    AIMessage(content=item.content)
                )

        # Initial LangGraph state
        initial_state = {
            "original_question": request.message,
            "question": request.message,
            "context": "",
            "sources": [],
            "retrieved_chunks_details": [],
            "answer": "",
            "relevance": "",
            "chat_history": chat_history,
            "retry_count": 0,
            "query_attempts": []
        }

        # Execute LangGraph workflow
        result = rag_graph.invoke(initial_state)

        # Remove duplicate source references
        unique_sources = []
        seen_sources = set()

        for source in result["sources"]:

            source_key = (
                source["filename"],
                source["page_number"]
            )

            if source_key not in seen_sources:

                seen_sources.add(source_key)
                unique_sources.append(source)

        # Return API response
        return {
            "reply": result["answer"],
            "retrieved_chunks": len(result["retrieved_chunks_details"]),
            "sources": unique_sources,
            "unique_sources_count": len(unique_sources),
            "relevance": result["relevance"],
            "retrieved_chunks_details": result["retrieved_chunks_details"],
            "original_question": result["original_question"],
            "rewritten_question": result["question"],
            "query_attempts": result["query_attempts"],
            "retry_count": result["retry_count"]
        }

    except Exception as error:

        print("LangGraph error:", str(error))

        raise HTTPException(
            status_code=500,
            detail=f"LangGraph RAG error: {str(error)}"
        )


# --------------------------------------------------
# Standalone Query Rewriting Test API
# --------------------------------------------------

@app.post("/test-query-rewriting")
def test_query_rewriting(request: ChatRequest):

    try:

        chat_history = []

        for item in request.history:

            if item.role == "user":

                chat_history.append(
                    HumanMessage(content=item.content)
                )

            else:

                chat_history.append(
                    AIMessage(content=item.content)
                )

        rewrite_state = {
            "question": request.message,
            "original_question": request.message,
            "context": "",
            "sources": [],
            "retrieved_chunks_details": [],
            "answer": "",
            "relevance": "",
            "chat_history": chat_history,
            "retry_count": 0,
            "query_attempts": []
        }

        result = rewrite_query(rewrite_state)

        return {
            "original_question": request.message,
            "rewritten_question": result["question"],
            "retry_count": result["retry_count"]
        }

    except Exception as error:

        print("Query rewriting error:", str(error))

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.get("/test-keyword-search")
def test_keyword_search(question: str):
    results = keyword_search(question, top_k=3)

    return {
        "question": question,
        "total_results": len(results),
        "results": results
    }


@app.get("/test-hybrid-search")
def test_hybrid_search(question: str):

    results = hybrid_search(question, top_k=3)

    return {
        "question": question,
        "total_results": len(results),
        "results": results
    }

# --------------------------------------------------
# Root API
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "AI Chatbot Backend is running!"
    }


# --------------------------------------------------
# ChromaDB Status API
# --------------------------------------------------

@app.get("/chroma-status")
def chroma_status():

    return {
        "collection_name": collection.name,
        "total_embeddings": collection.count()
    }
