import os
import hashlib
import tempfile
import logging
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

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
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
chroma_client = chromadb.PersistentClient(path="./chroma_db_hybrid")
collection = chroma_client.get_or_create_collection(
    name="hybrid_documents",
    embedding_function=embedding_fn
)

# ── BM25 INDEX ─────────────────────────────────────────────
# BM25 is a sparse retrieval algorithm
# It works on tokenized text — split into individual words
# We keep this in RAM alongside ChromaDB
bm25_index = None       # the BM25 model
bm25_chunks = []        # the actual chunk texts (parallel to BM25 index)
bm25_ids = []           # chunk IDs (to match with ChromaDB)

print("Hybrid RAG system ready!")


# ── FASTAPI APP ────────────────────────────────────────────
app = FastAPI(
    title="Hybrid RAG Pipeline",
    description="Dense (ChromaDB) + Sparse (BM25) retrieval",
    version="6.0"
)


# ── MODELS ─────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    n_results: int = 3
    search_mode: str = "hybrid"   # "dense", "sparse", or "hybrid"

class RAGResponse(BaseModel):
    answer: str
    question: str
    sources: list[str]
    search_mode: str
    n_chunks_retrieved: int


# ── HELPER: chunk text ─────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end - overlap
    return chunks


# ── HELPER: extract PDF text ───────────────────────────────
def extract_pdf_text(file_path: str) -> str:
    reader = PdfReader(file_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    return full_text


# ── HELPER: tokenize for BM25 ──────────────────────────────
def tokenize(text: str) -> list[str]:
    """
    Split text into lowercase words for BM25.
    BM25 works on word lists — not raw strings.
    Simple tokenization: lowercase + split on spaces.
    """
    return text.lower().split()


# ── HELPER: rebuild BM25 index ─────────────────────────────
def rebuild_bm25():
    """
    Rebuild the BM25 index from all stored chunks.
    Called after every upload so BM25 stays in sync with ChromaDB.
    """
    global bm25_index
    if bm25_chunks:
        tokenized = [tokenize(chunk) for chunk in bm25_chunks]
        bm25_index = BM25Okapi(tokenized)
        print(f"BM25 index rebuilt — {len(bm25_chunks)} chunks indexed")


# ── HELPER: dense search ───────────────────────────────────
def dense_search(question: str, n_results: int) -> list[str]:
    """
    Search using ChromaDB embeddings — semantic similarity.
    Finds chunks that MEAN something similar to the question.
    """
    results = collection.query(
        query_texts=[question],
        n_results=min(n_results, collection.count())
    )
    return results["documents"][0] if results["documents"] else []


# ── HELPER: sparse search ──────────────────────────────────
def sparse_search(question: str, n_results: int) -> list[str]:
    """
    Search using BM25 — keyword matching.
    Finds chunks that contain the exact words from the question.
    """
    if bm25_index is None or not bm25_chunks:
        return []

    # Tokenize the question
    query_tokens = tokenize(question)

    # BM25 scores every chunk against the question
    # Higher score = more keyword overlap
    scores = bm25_index.get_scores(query_tokens)

    # Get indices of top N chunks sorted by score (highest first)
    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:n_results]

    # Return the actual chunk texts
    return [bm25_chunks[i] for i in top_indices if scores[i] > 0]


# ── HELPER: hybrid search ──────────────────────────────────
def hybrid_search(question: str, n_results: int) -> list[str]:
    """
    Combine dense + sparse results.
    Takes top results from both, removes duplicates, returns merged list.
    This is Reciprocal Rank Fusion (RRF) — a simple but effective method.
    """
    # Get results from both methods
    dense_results = dense_search(question, n_results)
    sparse_results = sparse_search(question, n_results)

    # Combine — dense first (usually better quality), sparse adds unique matches
    seen = set()
    combined = []

    for chunk in dense_results + sparse_results:
        # Use first 100 chars as dedup key — avoid near-duplicate chunks
        key = chunk[:100]
        if key not in seen:
            seen.add(key)
            combined.append(chunk)

    # Return top n_results from combined list
    return combined[:n_results * 2]  # return more since we have two sources


# ── ROUTES ─────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "name": "Hybrid RAG Pipeline",
        "version": "6.0",
        "search_modes": ["dense", "sparse", "hybrid"],
        "steps": ["1. POST /upload", "2. POST /ask with search_mode"]
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_in_chromadb": collection.count(),
        "chunks_in_bm25": len(bm25_chunks),
        "bm25_ready": bm25_index is not None,
        "groq_key": bool(api_key)
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload PDF — stores in ChromaDB (dense) AND BM25 index (sparse)."""

    global bm25_chunks, bm25_ids

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files accepted.")

    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    # Extract and chunk
    text = extract_pdf_text(tmp_path)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text.")

    chunks = chunk_text(text, chunk_size=500, overlap=50)

    # Store in ChromaDB (dense)
    ids = []
    documents = []
    metadatas = []
    for i, chunk in enumerate(chunks):
        chunk_id = hashlib.md5(f"{file.filename}_{i}".encode()).hexdigest()
        ids.append(chunk_id)
        documents.append(chunk)
        metadatas.append({"source": file.filename, "chunk_index": i})

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    # Store in BM25 (sparse)
    # Add chunks that aren't already in the index
    for i, chunk in enumerate(chunks):
        chunk_id = hashlib.md5(f"{file.filename}_{i}".encode()).hexdigest()
        if chunk_id not in bm25_ids:
            bm25_chunks.append(chunk)
            bm25_ids.append(chunk_id)

    # Rebuild BM25 index with all chunks
    rebuild_bm25()

    logging.info(f"UPLOADED: {file.filename} — {len(chunks)} chunks")

    return {
        "message": "PDF uploaded to both ChromaDB and BM25 index",
        "filename": file.filename,
        "total_chunks": len(chunks),
        "chromadb_total": collection.count(),
        "bm25_total": len(bm25_chunks)
    }


@app.post("/ask")
def ask_question(request: QuestionRequest) -> RAGResponse:
    """Ask a question using dense, sparse, or hybrid search."""

    if collection.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded. Upload a PDF first."
        )

    # Choose search mode
    mode = request.search_mode.lower()
    if mode == "dense":
        retrieved_chunks = dense_search(request.question, request.n_results)
    elif mode == "sparse":
        retrieved_chunks = sparse_search(request.question, request.n_results)
    elif mode == "hybrid":
        retrieved_chunks = hybrid_search(request.question, request.n_results)
    else:
        raise HTTPException(
            status_code=400,
            detail="search_mode must be 'dense', 'sparse', or 'hybrid'"
        )

    if not retrieved_chunks:
        raise HTTPException(status_code=404, detail="No relevant chunks found.")

    # Build prompt with retrieved context
    context = "\n\n---\n\n".join(retrieved_chunks)
    prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided context.
If the answer is not in the context, say "I cannot find this information in the provided documents."
Never make up information.

Context:
{context}

Question: {request.question}

Answer:"""

    # Generate answer
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "Answer only from provided context."},
                {"role": "user", "content": prompt}
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    answer = response.choices[0].message.content

    logging.info(f"MODE: {mode} | QUESTION: {request.question}")
    logging.info(f"ANSWER: {answer}")
    logging.info(f"CHUNKS: {len(retrieved_chunks)}")
    logging.info("-" * 60)

    return RAGResponse(
        answer=answer,
        question=request.question,
        sources=retrieved_chunks,
        search_mode=mode,
        n_chunks_retrieved=len(retrieved_chunks)
    )


@app.get("/compare")
def compare_search_modes(question: str, n_results: int = 3):
    """
    Compare all 3 search modes side by side for the same question.
    Useful for seeing the difference between dense, sparse, and hybrid.
    """
    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents uploaded.")

    dense = dense_search(question, n_results)
    sparse = sparse_search(question, n_results)
    hybrid = hybrid_search(question, n_results)

    return {
        "question": question,
        "dense_chunks": len(dense),
        "sparse_chunks": len(sparse),
        "hybrid_chunks": len(hybrid),
        "dense_results": dense,
        "sparse_results": sparse,
        "hybrid_results": hybrid,
        "overlap": len(set(d[:100] for d in dense) & set(s[:100] for s in sparse))
    }


@app.get("/stats")
def stats():
    return {
        "chromadb_chunks": collection.count(),
        "bm25_chunks": len(bm25_chunks),
        "bm25_ready": bm25_index is not None,
        "embedding_model": "all-MiniLM-L6-v2",
        "sparse_model": "BM25Okapi"
    }