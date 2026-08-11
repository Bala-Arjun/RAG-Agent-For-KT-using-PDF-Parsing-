import os
import shutil
import uvicorn

from fastapi import FastAPI, UploadFile, File, HTTPException
from langserve import add_routes

from pydantic import BaseModel, Field

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from langgraph.graph import StateGraph, START, END
from typing import TypedDict


# ============================================================
# 1. API KEY
# ============================================================

GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]


# ============================================================
# 2. GEMINI MODEL
# ============================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0,
)


# ============================================================
# 3. GEMINI EMBEDDINGS
# ============================================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY,
)


# ============================================================
# 4. GLOBAL VECTOR STORE
# ============================================================

vector_store = None


# ============================================================
# 5. PDF UPLOAD DIRECTORY
# ============================================================

UPLOAD_DIR = "uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)


# ============================================================
# 6. PDF PROCESSING
# ============================================================

def process_pdf(pdf_path: str):

    global vector_store

    # Load PDF
    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    if not documents:
        raise ValueError("PDF contains no readable text.")

    # Split PDF into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("Could not create chunks from PDF.")

    # Create FAISS vector store
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    return {
        "pages": len(documents),
        "chunks": len(chunks),
    }


# ============================================================
# 7. LANGGRAPH STATE
# ============================================================

class RAGState(TypedDict):

    question: str

    context: str

    answer: str


# ============================================================
# 8. RETRIEVE NODE
# ============================================================

def retrieve(state: RAGState):

    global vector_store

    if vector_store is None:
        return {
            "context": "No PDF has been uploaded yet."
        }

    question = state["question"]

    documents = vector_store.similarity_search(
        question,
        k=4,
    )

    context = "\n\n".join(
        [
            f"Page {doc.metadata.get('page', 'unknown') + 1}:\n"
            f"{doc.page_content}"
            for doc in documents
        ]
    )

    return {
        "context": context
    }


# ============================================================
# 9. GENERATE NODE
# ============================================================

def generate(state: RAGState):

    question = state["question"]

    context = state["context"]

    prompt = f"""
You are a helpful PDF question-answering assistant.

Answer the user's question ONLY using the information
contained in the provided PDF context.

Do not use outside knowledge.

If the answer cannot be found in the PDF, say:

"I could not find the answer in the uploaded PDF."

PDF CONTEXT:
-------------------------
{context}
-------------------------

USER QUESTION:
{question}

Provide a clear and concise answer.
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }


# ============================================================
# 10. BUILD LANGGRAPH
# ============================================================

graph_builder = StateGraph(RAGState)

graph_builder.add_node(
    "retrieve",
    retrieve,
)

graph_builder.add_node(
    "generate",
    generate,
)

graph_builder.add_edge(
    START,
    "retrieve",
)

graph_builder.add_edge(
    "retrieve",
    "generate",
)

graph_builder.add_edge(
    "generate",
    END,
)

rag_graph = graph_builder.compile()


# ============================================================
# 11. LANGSERVE INPUT
# ============================================================

class RAGInput(BaseModel):

    input: str = Field(
        description="Question about the uploaded PDF"
    )


# ============================================================
# 12. LANGSERVE FORMATTER
# ============================================================

def format_input(x):

    if isinstance(x, dict):

        question = x["input"]

    else:

        question = x.input

    return {
        "question": question,
        "context": "",
        "answer": "",
    }


# ============================================================
# 13. EXTRACT FINAL ANSWER
# ============================================================

def extract_output(result):

    return result["answer"]


# ============================================================
# 14. RAG CHAIN
# ============================================================

rag_chain = (
    RunnableLambda(format_input)
    | rag_graph
    | RunnableLambda(extract_output)
).with_types(
    input_type=RAGInput,
    output_type=str,
)


# ============================================================
# 15. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="PDF RAG Agent",
    description="LangGraph RAG Agent for answering questions from uploaded PDFs",
    version="1.0",
)


# ============================================================
# 16. PDF UPLOAD ENDPOINT
# ============================================================

@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...)
):

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    file_path = os.path.join(
        UPLOAD_DIR,
        file.filename,
    )

    try:

        with open(file_path, "wb") as buffer:

            shutil.copyfileobj(
                file.file,
                buffer,
            )

        result = process_pdf(file_path)

        return {
            "message": "PDF uploaded and processed successfully.",
            "filename": file.filename,
            "pages": result["pages"],
            "chunks": result["chunks"],
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Error processing PDF: {str(e)}"
        )


# ============================================================
# 17. LANGSERVE RAG ENDPOINT
# ============================================================

add_routes(
    app,
    rag_chain,
    path="/rag",
)


# ============================================================
# 18. HEALTH CHECK
# ============================================================

@app.get("/")
def home():

    return {
        "message": "PDF RAG Agent is running.",
        "upload_endpoint": "/upload",
        "rag_endpoint": "/rag",
        "docs": "/docs",
        "playground": "/rag/playground/",
    }


# ============================================================
# 19. RUN SERVER
# ============================================================

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            8000,
        )
    )

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
    )
