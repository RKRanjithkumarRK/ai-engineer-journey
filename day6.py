import os
import logging
import hashlib
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
import tempfile

load_dotenv()

# ── LOGGING ────────────────────────────────────────────────
logging.basicConfig(
    filename="llm_logs.txt",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True
)

# ── GROQ CLIENT ────────────────────────────────────────────
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found.")
client = Groq(api_key=api_key)

# ── CHROMADB SETUP ─────────────────────────────────────────
# ChromaDB stores embeddings persistently in a local folder
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# Use sentence-transformers for embeddings — free, runs locally
# "all-MiniLM-L6-v2" is small, fast, and good quality
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# Create or get a collection — like a table in ChromaDB
collection = chroma_client.get_or_create_collection(
    name="documents",
    embedding_function=embedding_fn
)

print("ChromaDB ready")

# ── FASTAPI APP ────────────────────────────────────────────
app = FastAPI(
    title="RAG Pipeline",
    description="Upload PDFs and ask questions about them",
    version="5.0"
)

# ── MODELS ─────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    n_results: int = 3    # how many chunks to retrieve

class RAGResponse(BaseModel):
    answer: str
    question: str
    sources: list[str]    # the actual chunks used to answer
    n_chunks_retrieved: int


# ── HELPER: chunk text ─────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks.
    chunk_size = max characters per chunk
    overlap = characters shared between consecutive chunks
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():    # skip empty chunks
            chunks.append(chunk)
        start = end - overlap    # overlap creates context continuity

    return chunks


# ── HELPER: extract text from PDF ─────────────────────────
def extract_pdf_text(file_path: str) -> str:
    """Read all pages from a PDF and combine into one string."""
    reader = PdfReader(file_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    return full_text


class RAGResponse(BaseModel):
    answer: str
    question: str
    sources: list[str]
    n_chunks_retrieved: int

    
# ── ROUTES ─────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "name": "RAG Pipeline",
        "version": "5.0",
        "steps": ["1. POST /upload — upload a PDF", "2. POST /ask — ask a question"]
    }

@app.get("/health")
def health():
    doc_count = collection.count()
    return {
        "status": "ok",
        "chunks_in_database": doc_count,
        "groq_key": bool(api_key)
    }

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF file.
    Extracts text → splits into chunks → embeds → stores in ChromaDB.
    """

    # Only accept PDF files
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files accepted.")

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    # Extract text from PDF
    text = extract_pdf_text(tmp_path)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from PDF.")

    # Split into chunks
    chunks = chunk_text(text, chunk_size=500, overlap=50)

    # Store each chunk in ChromaDB with a unique ID
    ids = []
    documents = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        # Create unique ID from filename + chunk index
        chunk_id = hashlib.md5(f"{file.filename}_{i}".encode()).hexdigest()
        ids.append(chunk_id)
        documents.append(chunk)
        metadatas.append({
            "source": file.filename,
            "chunk_index": i
        })

    # Add to ChromaDB — it automatically embeds using our embedding_fn
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    logging.info(f"UPLOADED: {file.filename} — {len(chunks)} chunks stored")

    return {
        "message": "PDF uploaded and processed successfully",
        "filename": file.filename,
        "total_chunks": len(chunks),
        "total_characters": len(text)
    }


@app.post("/ask")
def ask_question(request: QuestionRequest) -> RAGResponse:
    """
    Ask a question about uploaded documents.
    Retrieves relevant chunks → sends to LLM with context → returns grounded answer.
    """

    if collection.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Upload a PDF first using POST /upload"
        )

    # Step 1 — RETRIEVE: find the most relevant chunks
    results = collection.query(
        query_texts=[request.question],
        n_results=min(request.n_results, collection.count())
    )

    # Extract the retrieved chunks
    retrieved_chunks = results["documents"][0]

    if not retrieved_chunks:
        raise HTTPException(status_code=404, detail="No relevant chunks found.")

    # Step 2 — AUGMENT: build a prompt with the retrieved context
    context = "\n\n---\n\n".join(retrieved_chunks)

    prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided context.
If the answer is not in the context, say "I cannot find this information in the provided documents."
Never make up information.

Context from documents:
{context}

Question: {request.question}

Answer (based only on the context above):"""

    # Step 3 — GENERATE: call Groq with the context-augmented prompt
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a precise assistant that only answers from provided context."},
                {"role": "user", "content": prompt}
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    answer = response.choices[0].message.content

    logging.info(f"QUESTION: {request.question}")
    logging.info(f"ANSWER: {answer}")
    logging.info(f"CHUNKS_USED: {len(retrieved_chunks)}")
    logging.info("-" * 60)

    return RAGResponse(
        answer=answer,
        question=request.question,
        sources=retrieved_chunks,
        n_chunks_retrieved=len(retrieved_chunks)
    )


@app.get("/stats")
def stats():
    """See what's in the vector database."""
    count = collection.count()
    return {
        "total_chunks_stored": count,
        "collection_name": "documents",
        "embedding_model": "all-MiniLM-L6-v2"
    }


@app.delete("/clear")
def clear_database():
    """Wipe all documents from ChromaDB."""
    global collection
    chroma_client.delete_collection("documents")
    collection = chroma_client.get_or_create_collection(
        name="documents",
        embedding_function=embedding_fn
    )
    return {"message": "All documents cleared from database."}