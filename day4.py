import os
import logging
import time
import redis
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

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
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")
client = Groq(api_key=api_key)

# ── REDIS CLIENT ───────────────────────────────────────────
cache = redis.Redis(
    host="localhost",
    port=6379,
    db=0,
    decode_responses=True
)
try:
    cache.ping()
    print("Redis connected successfully")
except redis.ConnectionError:
    raise RuntimeError("Redis is not running.")

# ── POSTGRESQL SETUP ───────────────────────────────────────
# Connection string format: postgresql://username:password@host:port/database
DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/ai_engineer"

# Create the engine — this is the connection to PostgreSQL
engine = create_engine(DATABASE_URL)

# Base class for all database table definitions
Base = declarative_base()

# Session factory — used to open/close database sessions
SessionLocal = sessionmaker(bind=engine)

# ── DATABASE TABLE DEFINITION ──────────────────────────────
class ChatHistory(Base):
    __tablename__ = "chat_history"   # name of the table in PostgreSQL

    id          = Column(Integer, primary_key=True, index=True)
    prompt      = Column(Text, nullable=False)
    response    = Column(Text, nullable=False)
    system_prompt = Column(Text)
    model       = Column(String(100))
    duration    = Column(Float)
    from_cache  = Column(String(10))
    created_at  = Column(DateTime, default=datetime.utcnow)

# Create the table if it doesn't exist yet
Base.metadata.create_all(bind=engine)
print("PostgreSQL connected and table ready")

# ── FASTAPI APP ────────────────────────────────────────────
app = FastAPI(
    title="My AI Server with Database",
    description="FastAPI + Groq + Redis + PostgreSQL",
    version="3.0"
)

# ── MODELS ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    prompt: str
    system_prompt: str = "You are a helpful AI assistant."
    use_cache: bool = True

class ChatResponse(BaseModel):
    answer: str
    duration: float
    model: str
    from_cache: bool

class HistoryItem(BaseModel):
    id: int
    prompt: str
    response: str
    model: str
    duration: float
    from_cache: str
    created_at: str

# ── HELPER: cache key ──────────────────────────────────────
def make_cache_key(prompt: str, system_prompt: str) -> str:
    return f"chat:{prompt.strip().lower()}:{system_prompt.strip().lower()}"

# ── HELPER: save to database ───────────────────────────────
def save_to_db(prompt, response, system_prompt, model, duration, from_cache):
    db = SessionLocal()
    try:
        record = ChatHistory(
            prompt=prompt,
            response=response,
            system_prompt=system_prompt,
            model=model,
            duration=duration,
            from_cache=str(from_cache)
        )
        db.add(record)
        db.commit()
    except Exception as e:
        db.rollback()
        logging.error(f"Database error: {str(e)}")
    finally:
        db.close()

# ── ROUTES ─────────────────────────────────────────────────
@app.get("/")
def root():
    return {"name": "My AI Server", "version": "3.0", "storage": ["Redis", "PostgreSQL"]}

@app.get("/health")
def health_check():
    redis_ok = False
    try:
        cache.ping()
        redis_ok = True
    except:
        pass

    db_ok = False
    try:
        db = SessionLocal()
        db.execute(__import__('sqlalchemy').text("SELECT 1"))
        db_ok = True
        db.close()
    except:
        pass

    return {
        "status": "ok",
        "groq_key_loaded": bool(api_key),
        "redis_connected": redis_ok,
        "postgres_connected": db_ok
    }

@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    model_name = "llama-3.1-8b-instant"
    cache_key  = make_cache_key(request.prompt, request.system_prompt)

    # Check cache first
    if request.use_cache:
        cached = cache.get(cache_key)
        if cached:
            cached_data = json.loads(cached)
            save_to_db(
                prompt=request.prompt,
                response=cached_data["answer"],
                system_prompt=request.system_prompt,
                model=model_name,
                duration=0.0,
                from_cache=True
            )
            logging.info(f"CACHE HIT | {request.prompt}")
            return ChatResponse(
                answer=cached_data["answer"],
                duration=0.0,
                model=model_name,
                from_cache=True
            )

    # Cache miss — call Groq
    start = time.time()
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": request.system_prompt},
                {"role": "user",   "content": request.prompt}
            ]
        )
    except Exception as e:
        logging.error(f"Groq API error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Groq API error: {str(e)}")

    answer   = response.choices[0].message.content
    duration = round(time.time() - start, 2)

    # Store in Redis cache
    if request.use_cache:
        cache.setex(
            name=cache_key,
            time=3600,
            value=json.dumps({"answer": answer})
        )

    # Save to PostgreSQL permanently
    save_to_db(
        prompt=request.prompt,
        response=answer,
        system_prompt=request.system_prompt,
        model=model_name,
        duration=duration,
        from_cache=False
    )

    logging.info(f"CACHE MISS | {request.prompt}")
    logging.info(f"RESPONSE: {answer}")
    logging.info(f"TIME: {duration}s")
    logging.info("-" * 60)

    return ChatResponse(
        answer=answer,
        duration=duration,
        model=model_name,
        from_cache=False
    )

@app.get("/history")
def get_history(limit: int = 10):
    db = SessionLocal()
    try:
        # Get last N conversations, newest first
        records = db.query(ChatHistory)\
                    .order_by(ChatHistory.created_at.desc())\
                    .limit(limit)\
                    .all()

        return {
            "total_shown": len(records),
            "conversations": [
                {
                    "id": r.id,
                    "prompt": r.prompt,
                    "response": r.response[:100] + "..." if len(r.response) > 100 else r.response,
                    "model": r.model,
                    "duration": r.duration,
                    "from_cache": r.from_cache,
                    "created_at": str(r.created_at)
                }
                for r in records
            ]
        }
    finally:
        db.close()

@app.get("/history/count")
def history_count():
    db = SessionLocal()
    try:
        count = db.query(ChatHistory).count()
        return {"total_conversations": count}
    finally:
        db.close()