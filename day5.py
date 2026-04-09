import os
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()

# ── LOGGING ────────────────────────────────────────────────
logging.basicConfig(
    filename="llm_logs.txt",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True
)

# ── LLM ────────────────────────────────────────────────────
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0
)

# ── MEMORY ─────────────────────────────────────────────────
# In LangChain 1.x, we manage memory manually as a message list
# This is actually cleaner and easier to understand
chat_history = []   # stores HumanMessage and AIMessage objects

# ── TOOLS ──────────────────────────────────────────────────
search = DuckDuckGoSearchRun()

def calculator(expression: str) -> str:
    """Safely evaluate a math expression."""
    try:
        allowed = {
            "__builtins__": {},
            "abs": abs, "round": round,
            "min": min, "max": max,
            "sum": sum, "pow": pow
        }
        result = eval(expression, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Calculator error: {str(e)}"

def web_search(query: str) -> str:
    """Search the web for current information."""
    try:
        return search.run(query)
    except Exception as e:
        return f"Search error: {str(e)}"

# ── SMART CHAT FUNCTION ────────────────────────────────────
def smart_chat(user_message: str) -> str:
    """
    Decide which tool to use (if any), use it, then form a final answer.
    This is manual ReAct — Reason then Act.
    """

    # Step 1 — REASON: ask the LLM what it needs to do
    reasoning_prompt = f"""You are a helpful AI assistant with access to two tools:
1. Calculator — for any math calculation
2. WebSearch — for current information, news, facts

Conversation so far:
{get_history_as_text()}

User message: {user_message}

First, decide: do you need a tool?
- If math is needed, reply exactly: USE_CALCULATOR: <expression>
- If web search is needed, reply exactly: USE_WEBSEARCH: <query>
- If no tool needed, reply directly with your answer.

Reply now:"""

    reasoning_messages = [HumanMessage(content=reasoning_prompt)]
    reasoning_response = llm.invoke(reasoning_messages)
    reasoning = reasoning_response.content.strip()

    # Step 2 — ACT: use the tool if needed
    if reasoning.startswith("USE_CALCULATOR:"):
        expression = reasoning.replace("USE_CALCULATOR:", "").strip()
        tool_result = calculator(expression)

        # Step 3 — form final answer with tool result
        final_prompt = f"""The user asked: {user_message}
You used the calculator with expression: {expression}
Calculator result: {tool_result}
Now give the user a clear, friendly final answer."""

        final_response = llm.invoke([HumanMessage(content=final_prompt)])
        return final_response.content

    elif reasoning.startswith("USE_WEBSEARCH:"):
        query = reasoning.replace("USE_WEBSEARCH:", "").strip()
        tool_result = web_search(query)

        # Step 3 — form final answer with search results
        final_prompt = f"""The user asked: {user_message}
You searched the web for: {query}
Search results: {tool_result[:2000]}
Now give the user a clear, concise final answer based on these results."""

        final_response = llm.invoke([HumanMessage(content=final_prompt)])
        return final_response.content

    else:
        # No tool needed — direct answer
        return reasoning


def get_history_as_text() -> str:
    """Convert chat history list to readable text."""
    if not chat_history:
        return "No conversation yet."
    result = ""
    for msg in chat_history:
        if isinstance(msg, HumanMessage):
            result += f"Human: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            result += f"AI: {msg.content}\n"
    return result


# ── FASTAPI APP ────────────────────────────────────────────
app = FastAPI(
    title="My AI Agent",
    description="FastAPI + LangChain + Memory + Tools",
    version="4.0"
)

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str
    message: str

@app.get("/")
def root():
    return {
        "name": "My AI Agent",
        "version": "4.0",
        "features": ["LangChain", "Manual Memory", "Calculator tool", "Web search tool"]
    }

@app.get("/health")
def health():
    return {"status": "ok", "groq_key": bool(os.getenv("GROQ_API_KEY"))}

@app.get("/history")
def get_history():
    """See the full conversation memory."""
    return {
        "total_messages": len(chat_history),
        "conversation": [
            {
                "role": "human" if isinstance(m, HumanMessage) else "ai",
                "content": m.content
            }
            for m in chat_history
        ]
    }

@app.delete("/history")
def clear_history():
    """Wipe memory — start fresh."""
    chat_history.clear()
    return {"message": "Conversation memory cleared."}

@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    try:
        # Get smart reply (with tools if needed)
        reply = smart_chat(request.message)

        # Save to memory
        chat_history.append(HumanMessage(content=request.message))
        chat_history.append(AIMessage(content=reply))

        logging.info(f"USER: {request.message}")
        logging.info(f"AGENT: {reply}")
        logging.info("-" * 60)

        return ChatResponse(reply=reply, message=request.message)

    except Exception as e:
        logging.error(f"Agent error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))