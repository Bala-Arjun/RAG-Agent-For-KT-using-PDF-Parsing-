import os
import shutil
import uvicorn

from typing import TypedDict

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
)

from fastapi.responses import HTMLResponse

from langserve import add_routes

from pydantic import BaseModel, Field

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.runnables import RunnableLambda
from langchain_core.documents import Document

from langgraph.graph import (
    StateGraph,
    START,
    END,
)


# ============================================================
# 1. API KEY
# ============================================================

GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]


# ============================================================
# 2. GEMINI 2.5 FLASH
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
# 4. VECTOR STORE
# ============================================================

vector_store = None


# ============================================================
# 5. UPLOAD DIRECTORY
# ============================================================

UPLOAD_DIR = "uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)


# ============================================================
# 6. PROCESS PDF
# ============================================================

def process_pdf(pdf_path: str):

    global vector_store

    # -------------------------
    # Load PDF
    # -------------------------

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    if not documents:
        raise ValueError(
            "The PDF does not contain readable text."
        )

    # -------------------------
    # Split into chunks
    # -------------------------

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )

    chunks = text_splitter.split_documents(
        documents
    )

    if not chunks:
        raise ValueError(
            "Could not create chunks from the PDF."
        )

    # -------------------------
    # Create FAISS vector store
    # -------------------------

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
# 8. RETRIEVAL NODE
# ============================================================

def retrieve(state: RAGState):

    global vector_store

    if vector_store is None:

        return {
            "context": ""
        }

    question = state["question"]

    # Retrieve the 4 most relevant chunks

    documents = vector_store.similarity_search(
        question,
        k=4,
    )

    context_parts = []

    for doc in documents:

        page_number = doc.metadata.get(
            "page",
            "unknown"
        )

        if isinstance(page_number, int):
            page_number += 1

        context_parts.append(
            f"Page {page_number}:\n"
            f"{doc.page_content}"
        )

    context = "\n\n".join(
        context_parts
    )

    return {
        "context": context
    }


# ============================================================
# 9. GENERATION NODE
# ============================================================

def generate(state: RAGState):

    question = state["question"]

    context = state["context"]

    if not context:

        return {
            "answer":
            "Please upload a PDF before asking questions."
        }

    prompt = f"""
You are a helpful PDF question-answering assistant.

Answer the user's question ONLY using the information
contained in the PDF context below.

Do NOT use outside knowledge.

If the answer cannot be found in the PDF, respond exactly:

I could not find the answer in the uploaded PDF.

PDF CONTEXT
==============================

{context}

==============================

USER QUESTION:

{question}

==============================

Give a clear and concise answer.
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
# 12. FORMAT INPUT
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
# 13. EXTRACT OUTPUT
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
# 15. FASTAPI
# ============================================================

app = FastAPI(
    title="PDF RAG Agent",
    description=(
        "LangGraph RAG Agent that reads uploaded PDFs "
        "and answers questions using the PDF content."
    ),
    version="1.0",
)


# ============================================================
# 16. HOME PAGE
# ============================================================

@app.get("/")
def home():

    return {
        "message": "PDF RAG Agent is running.",
        "upload": "/upload",
        "user_interface": "/ui",
        "rag_endpoint": "/rag",
        "documentation": "/docs",
        "playground": "/rag/playground/",
    }


# ============================================================
# 17. PDF UPLOAD ENDPOINT
# ============================================================

@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...)
):

    # -------------------------
    # Check file
    # -------------------------

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No file was selected."
        )

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    # -------------------------
    # Save PDF
    # -------------------------

    safe_filename = os.path.basename(
        file.filename
    )

    file_path = os.path.join(
        UPLOAD_DIR,
        safe_filename,
    )

    try:

        with open(
            file_path,
            "wb"
        ) as buffer:

            shutil.copyfileobj(
                file.file,
                buffer,
            )

        # -------------------------
        # Process PDF
        # -------------------------

        result = process_pdf(
            file_path
        )

        return {
            "message":
            "PDF uploaded and processed successfully.",

            "filename":
            safe_filename,

            "pages":
            result["pages"],

            "chunks":
            result["chunks"],
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Error processing PDF: {str(e)}"
        )


# ============================================================
# 18. LANGSERVE ROUTE
# ============================================================

add_routes(
    app,
    rag_chain,
    path="/rag",
)


# ============================================================
# 19. SIMPLE WEB INTERFACE
# ============================================================

@app.get(
    "/ui",
    response_class=HTMLResponse
)
async def rag_ui():

    return """
<!DOCTYPE html>

<html>

<head>

    <title>PDF RAG Agent</title>

    <meta
        name="viewport"
        content="width=device-width, initial-scale=1"
    >

    <style>

        body {

            font-family:
                Arial,
                sans-serif;

            max-width:
                900px;

            margin:
                40px auto;

            padding:
                20px;

            background:
                #f5f5f5;
        }


        h1 {

            color:
                #333;

        }


        .card {

            background:
                white;

            padding:
                25px;

            margin-top:
                20px;

            border-radius:
                10px;

            box-shadow:
                0 2px 8px
                rgba(0,0,0,0.1);

        }


        input[type="file"] {

            margin-top:
                10px;

        }


        input[type="text"] {

            width:
                95%;

            padding:
                12px;

            margin-top:
                10px;

            border:
                1px solid #ccc;

            border-radius:
                6px;

        }


        button {

            padding:
                10px 18px;

            border:
                none;

            border-radius:
                6px;

            background:
                #4f46e5;

            color:
                white;

            cursor:
                pointer;

            margin-top:
                12px;

        }


        button:hover {

            background:
                #3730a3;

        }


        #status {

            margin-top:
                15px;

            font-weight:
                bold;

        }


        #answer {

            margin-top:
                20px;

            padding:
                15px;

            background:
                #f0fdf4;

            border-radius:
                8px;

            white-space:
                pre-wrap;

            line-height:
                1.6;

        }


        .loading {

            color:
                #555;

        }

    </style>

</head>


<body>


    <h1>
        📄 PDF RAG Agent
    </h1>


    <div class="card">

        <h2>
            1. Upload your PDF
        </h2>

        <p>
            Select a PDF and upload it to the RAG system.
        </p>


        <input
            type="file"
            id="pdfFile"
            accept=".pdf"
        >


        <br>


        <button
            onclick="uploadPDF()"
        >
            Upload PDF
        </button>


        <div id="status"></div>

    </div>



    <div class="card">

        <h2>
            2. Ask a question
        </h2>

        <p>
            Ask anything related to the uploaded PDF.
        </p>


        <input
            type="text"
            id="question"
            placeholder="Example: What is this document about?"
        >


        <br>


        <button
            onclick="askQuestion()"
        >
            Ask Question
        </button>


        <div id="answer">
        </div>

    </div>



<script>


async function uploadPDF() {

    const fileInput =
        document.getElementById(
            "pdfFile"
        );


    const status =
        document.getElementById(
            "status"
        );


    if (!fileInput.files.length) {

        status.innerText =
            "❌ Please select a PDF first.";

        return;

    }


    const formData =
        new FormData();


    formData.append(
        "file",
        fileInput.files[0]
    );


    status.innerText =
        "⏳ Uploading and processing PDF...";


    try {

        const response =
            await fetch(
                "/upload",
                {
                    method:
                        "POST",

                    body:
                        formData
                }
            );


        const data =
            await response.json();


        if (!response.ok) {

            status.innerText =
                "❌ Error: " +
                data.detail;

            return;

        }


        status.innerText =
            "✅ PDF processed successfully. " +
            "Pages: " +
            data.pages +
            " | Chunks: " +
            data.chunks;

    }


    catch (error) {

        status.innerText =
            "❌ Upload failed: " +
            error;

    }

}



async function askQuestion() {

    const question =
        document.getElementById(
            "question"
        ).value;


    const answer =
        document.getElementById(
            "answer"
        );


    if (!question.trim()) {

        answer.innerText =
            "❌ Please enter a question.";

        return;

    }


    answer.innerText =
        "⏳ Searching the PDF and generating answer...";


    try {

        const response =
            await fetch(
                "/rag/invoke",
                {

                    method:
                        "POST",

                    headers:
                        {
                            "Content-Type":
                                "application/json"
                        },

                    body:
                        JSON.stringify({

                            input:
                                {
                                    input:
                                        question
                                }

                        })

                }
            );


        const data =
            await response.json();


        if (!response.ok) {

            answer.innerText =
                "❌ Error: " +
                JSON.stringify(data);

            return;

        }


        answer.innerText =
            data.output;

    }


    catch (error) {

        answer.innerText =
            "❌ Request failed: " +
            error;

    }

}


</script>


</body>

</html>
"""


# ============================================================
# 20. RUN SERVER
# ============================================================

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            8000
        )
    )


    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
    )
