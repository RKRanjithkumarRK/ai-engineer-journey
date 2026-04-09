import os
import json
import logging
import time
import redis
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv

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
# Connect to Redis running locally on default port 6379
cache = redis.Redis(
    host="localhost",
    port=6379,
    db=0,
    decode_responses=True   # return strings, not bytes
)

# Test Redis connection at startup — fail fast if Redis isn't running
try:
    cache.ping()
    print("Redis connected successfully")
except redis.ConnectionError:
    raise RuntimeError("Redis is not running. Start it with: redis-server")

# ── FASTAPI APP ────────────────────────────────────────────
app = FastAPI(
    title="My AI Server with Caching",
    description="FastAPI + Groq + Redis cache",
    version="2.0"
)

# ── MODELS ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    prompt: str
    system_prompt: str = "You are a helpful AI assistant."
    use_cache: bool = True    # allow caller to skip cache if they want

class ChatResponse(BaseModel):
    answer: str
    duration: float
    model: str
    from_cache: bool          # tells caller whether this came from cache


# ── HELPER: build cache key ────────────────────────────────
def make_cache_key(prompt: str, system_prompt: str) -> str:
    # Combine prompt + system_prompt so different system prompts
    # for the same question get different cache entries
    return f"chat:{prompt.strip().lower()}:{system_prompt.strip().lower()}"


# ── ROUTES ─────────────────────────────────────────────────
@app.get("/")
def root():
    return {"name": "My AI Server", "version": "2.0", "cache": "Redis"}

@app.get("/health")
def health_check():
    # Check both Groq key and Redis connection
    redis_ok = False
    try:
        cache.ping()
        redis_ok = True
    except:
        pass

    return {
        "status": "ok",
        "groq_key_loaded": bool(os.getenv("GROQ_API_KEY")),
        "redis_connected": redis_ok
    }

@app.get("/cache/stats")
def cache_stats():
    # Show how many keys are in Redis right now
    total_keys = cache.dbsize()
    return {
        "total_cached_responses": total_keys,
        "message": f"{total_keys} responses stored in cache"
    }

@app.delete("/cache/clear")
def clear_cache():
    # Wipe all cached responses
    cache.flushdb()
    return {"message": "Cache cleared successfully"}


@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:

    model_name  = "llama-3.1-8b-instant"
    cache_key   = make_cache_key(request.prompt, request.system_prompt)

    # ── STEP 1: Check cache first ──────────────────────────
    if request.use_cache:
        cached = cache.get(cache_key)
        if cached:
            # Cache HIT — return immediately, no Groq call needed
            cached_data = json.loads(cached)
            logging.info(f"CACHE HIT | PROMPT: {request.prompt}")
            return ChatResponse(
                answer=cached_data["answer"],
                duration=0.0,          # instant — from memory
                model=model_name,
                from_cache=True
            )

    # ── STEP 2: Cache MISS — call Groq ────────────────────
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

    # ── STEP 3: Store in cache for next time ──────────────
    if request.use_cache:
        cache_data = json.dumps({"answer": answer})
        cache.setex(
            name=cache_key,
            time=3600,        # expire after 1 hour (3600 seconds)
            value=cache_data
        )

    # ── STEP 4: Log and return ─────────────────────────────
    logging.info(f"CACHE MISS | PROMPT: {request.prompt}")
    logging.info(f"RESPONSE: {answer}")
    logging.info(f"TIME: {duration}s")
    logging.info("-" * 60)

    return ChatResponse(
        answer=answer,
        duration=duration,
        model=model_name,
        from_cache=False
    )