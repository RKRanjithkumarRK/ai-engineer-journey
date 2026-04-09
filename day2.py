import os
import logging
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ── LOGGING SETUP ──────────────────────────────────────────
logging.basicConfig(
    filename="llm_logs.txt",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True    # force=True prevents conflict if Day 1 already set up logging
)

# ── GROQ CLIENT ────────────────────────────────────────────
# Check key loaded correctly — if None, server will crash on first request
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=api_key)

# ── FASTAPI APP ────────────────────────────────────────────
app = FastAPI(
    title="My AI Server",
    description="A FastAPI server that talks to an LLM via Groq",
    version="1.0"
)

# ── REQUEST MODEL ──────────────────────────────────────────
# Defines the exact shape of data coming INTO your API
# If the request doesn't match this shape, FastAPI auto-rejects it with 422
class ChatRequest(BaseModel):
    prompt: str                                              # required
    system_prompt: str = "You are a helpful AI assistant."  # optional, has default

# ── RESPONSE MODEL ─────────────────────────────────────────
# Defines the exact shape of data going OUT of your API
class ChatResponse(BaseModel):
    answer: str
    duration: float
    model: str

# ── ROUTE 1: Root ──────────────────────────────────────────
@app.get("/")
def root():
    return {
        "name": "My AI Server",
        "version": "1.0",
        "available_routes": ["/health", "/chat", "/docs"]
    }

# ── ROUTE 2: Health check ──────────────────────────────────
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "Server is running",
        "groq_key_loaded": bool(os.getenv("GROQ_API_KEY"))
    }

# ── ROUTE 3: Chat ──────────────────────────────────────────
@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:

    model_name = "llama-3.1-8b-instant"
    start = time.time()

    # Wrap in try/except so errors show as proper JSON, not 500 crashes
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": request.system_prompt},
                {"role": "user",   "content": request.prompt}
            ]
        )
    except Exception as e:
        # Log the error then return a proper HTTP error response
        logging.error(f"Groq API error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Groq API error: {str(e)}")

    answer   = response.choices[0].message.content
    duration = round(time.time() - start, 2)

    # Log the full interaction
    logging.info(f"PROMPT: {request.prompt}")
    logging.info(f"RESPONSE: {answer}")
    logging.info(f"TIME: {duration}s")
    logging.info(f"MODEL: {model_name}")
    logging.info("-" * 60)

    return ChatResponse(
        answer=answer,
        duration=duration,
        model=model_name
    )

@app.get("/ping")
def ping():
    return {"message": "pong"}