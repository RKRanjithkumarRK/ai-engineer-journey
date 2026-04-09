import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

load_dotenv()

# ── TWO LLM INSTANCES ─────────────────────────────────────
# One for non-streaming decisions (routing, tool calls)
# One for streaming final answers (what the user sees)
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0
)

llm_streaming = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0,
    streaming=True        # ← this single flag enables streaming
)

search = DuckDuckGoSearchRun()


# ── STATE ─────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    tool_result: str
    next_action: str


# ── NODES ─────────────────────────────────────────────────
def reasoning_node(state: AgentState) -> AgentState:
    """
    Decides what to do — uses regular non-streaming LLM.
    No point streaming a routing decision the user never sees.
    """
    print("\n[REASONING] Deciding what to do...")

    messages = state["messages"]
    last_message = messages[-1].content

    system = """You are a helpful AI assistant with two tools: Calculator and WebSearch.
Decide what to do based on the user message.
Reply with EXACTLY one of:
- USE_CALCULATOR: <math expression>
- USE_WEBSEARCH: <search query>
- ANSWER_DIRECTLY: <your answer>"""

    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=f"User message: {last_message}")
    ])

    decision = response.content.strip()
    print(f"[REASONING] Decision: {decision[:60]}")

    if decision.startswith("USE_CALCULATOR:"):
        return {
            "messages": messages,
            "tool_result": decision.replace("USE_CALCULATOR:", "").strip(),
            "next_action": "calculator"
        }
    elif decision.startswith("USE_WEBSEARCH:"):
        return {
            "messages": messages,
            "tool_result": decision.replace("USE_WEBSEARCH:", "").strip(),
            "next_action": "search"
        }
    else:
        return {
            "messages": messages,
            "tool_result": decision.replace("ANSWER_DIRECTLY:", "").strip(),
            "next_action": "answer"
        }


def calculator_node(state: AgentState) -> AgentState:
    print("\n[CALCULATOR] Running calculation...")

    expression = state["tool_result"]
    try:
        allowed = {
            "__builtins__": {},
            "abs": abs, "round": round,
            "min": min, "max": max,
            "sum": sum, "pow": pow
        }
        result = eval(expression, allowed)
        calc_result = f"Result: {result}"
    except Exception as e:
        calc_result = f"Calculator error: {str(e)}"

    print(f"[CALCULATOR] {calc_result}")

    return {
        "messages": state["messages"],
        "tool_result": calc_result,
        "next_action": "answer"
    }


def search_node(state: AgentState) -> AgentState:
    print("\n[SEARCH] Searching the web...")

    query = state["tool_result"]
    try:
        result = search.run(query)
        search_result = result[:2000]
        print(f"[SEARCH] Found {len(search_result)} characters")
    except Exception as e:
        search_result = f"Search failed: {str(e)}"
        print(f"[SEARCH] Failed — {str(e)}")

    return {
        "messages": state["messages"],
        "tool_result": search_result,
        "next_action": "answer"
    }


def answer_node(state: AgentState) -> AgentState:
    """
    Generates the final answer — uses STREAMING LLM.
    This is what the user sees, so we stream it word by word.
    """
    messages = state["messages"]
    tool_result = state["tool_result"]
    last_message = messages[-1].content

    print("\n[ANSWER] Generating response (streaming):")
    print("-" * 40)

    # Build the prompt based on whether a tool was used
    if tool_result and not tool_result.startswith("ANSWER_DIRECTLY"):
        prompt = f"""User asked: {last_message}
Tool result: {tool_result}
Give a clear, friendly final answer using this result."""
    else:
        prompt = tool_result if tool_result else last_message

    # ── STREAMING ─────────────────────────────────────────
    # Instead of llm.invoke() which waits for the full response,
    # llm_streaming.stream() returns a generator —
    # each iteration gives you the next chunk of text as it arrives
    full_response = ""

    for chunk in llm_streaming.stream([HumanMessage(content=prompt)]):
        # chunk.content is the new text that just arrived
        # could be a word, half a word, or a few words
        token = chunk.content
        print(token, end="", flush=True)
        # end="" — don't add newline after each token
        # flush=True — force print immediately, don't wait to buffer
        full_response += token

    print("\n" + "-" * 40)

    return {
        "messages": messages + [AIMessage(content=full_response)],
        "tool_result": "",
        "next_action": "done"
    }


# ── ROUTER ────────────────────────────────────────────────
def route(state: AgentState) -> str:
    action = state["next_action"]
    if action == "calculator":
        return "calculator"
    elif action == "search":
        return "search"
    else:
        return "answer"


# ── BUILD GRAPH ───────────────────────────────────────────
graph_builder = StateGraph(AgentState)

graph_builder.add_node("reasoning", reasoning_node)
graph_builder.add_node("calculator", calculator_node)
graph_builder.add_node("search", search_node)
graph_builder.add_node("answer", answer_node)

graph_builder.set_entry_point("reasoning")

graph_builder.add_conditional_edges(
    "reasoning",
    route,
    {
        "calculator": "calculator",
        "search": "search",
        "answer": "answer"
    }
)

graph_builder.add_edge("calculator", "answer")
graph_builder.add_edge("search", "answer")
graph_builder.add_edge("answer", END)

agent = graph_builder.compile()

print("Streaming agent ready!")
print("=" * 60)


# ── RUN AGENT ─────────────────────────────────────────────
def chat(user_message: str) -> str:
    print(f"\nUSER: {user_message}")

    initial_state = {
        "messages": [HumanMessage(content=user_message)],
        "tool_result": "",
        "next_action": ""
    }

    final_state = agent.invoke(initial_state)

    ai_messages = [m for m in final_state["messages"] if isinstance(m, AIMessage)]
    return ai_messages[-1].content if ai_messages else ""


# ── TESTS ─────────────────────────────────────────────────
if __name__ == "__main__":

    print("\nTest 1 — Direct answer (streaming):")
    chat("Explain what LangGraph is in 3 sentences.")

    print("\n\nTest 2 — Calculator (tool + streaming answer):")
    chat("What is 1234 multiplied by 5678?")

    print("\n\nTest 3 — Web search (tool + streaming answer):")
    chat("What is the latest news about open source AI models?")

    print("\n\nTest 4 — Long streaming response:")
    chat("Explain how RAG pipelines work and why they are useful for AI engineers.")