import os
import sqlite3
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

# ── LLM ────────────────────────────────────────────────────
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0
)

search = DuckDuckGoSearchRun()

def calculator(expression: str) -> str:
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


# ── STATE ──────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    tool_result: str
    next_action: str


# ── NODES ──────────────────────────────────────────────────
def reasoning_node(state: AgentState) -> AgentState:
    messages = state["messages"]

    history_messages = []
    for m in messages:
        if isinstance(m, HumanMessage):
            history_messages.append(HumanMessage(content=m.content))
        elif isinstance(m, AIMessage):
            history_messages.append(AIMessage(content=m.content))

    last_message = messages[-1].content

    system = """You are a helpful AI assistant with memory of the full conversation.
You have two tools: Calculator and WebSearch.
You remember everything said in this conversation — names, facts, calculations, everything.

Reply with EXACTLY one of:
- USE_CALCULATOR: <math expression>
- USE_WEBSEARCH: <search query>
- ANSWER_DIRECTLY: <your answer>

When answering directly, use the full conversation history to give context-aware answers."""

    all_messages = [SystemMessage(content=system)] + history_messages[:-1] + [
        HumanMessage(content=f"Based on our conversation history above, respond to: {last_message}")
    ]

    response = llm.invoke(all_messages)
    decision = response.content.strip()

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
        answer = decision.replace("ANSWER_DIRECTLY:", "").strip()
        return {
            "messages": messages,
            "tool_result": answer,
            "next_action": "answer"
        }


def calculator_node(state: AgentState) -> AgentState:
    expression = state["tool_result"]
    result = calculator(expression)
    return {
        "messages": state["messages"],
        "tool_result": result,
        "next_action": "answer"
    }


def search_node(state: AgentState) -> AgentState:
    query = state["tool_result"]
    try:
        result = search.run(query)
        return {
            "messages": state["messages"],
            "tool_result": result[:2000],
            "next_action": "answer"
        }
    except Exception as e:
        return {
            "messages": state["messages"],
            "tool_result": f"Search failed: {str(e)}",
            "next_action": "answer"
        }


def answer_node(state: AgentState) -> AgentState:
    messages = state["messages"]
    tool_result = state["tool_result"]
    last_message = messages[-1].content

    if tool_result:
        if tool_result.startswith("Result:") or tool_result.startswith("Search"):
            prompt = f"""User asked: {last_message}
Tool returned: {tool_result}
Give a clear, friendly final answer."""
            response = llm.invoke([HumanMessage(content=prompt)])
            final_answer = response.content
        else:
            final_answer = tool_result
    else:
        final_answer = "I could not generate an answer."

    return {
        "messages": messages + [AIMessage(content=final_answer)],
        "tool_result": "",
        "next_action": "done"
    }


# ── ROUTER ─────────────────────────────────────────────────
def route(state: AgentState) -> str:
    action = state["next_action"]
    if action == "calculator":
        return "calculator"
    elif action == "search":
        return "search"
    else:
        return "answer"


# ── BUILD GRAPH ────────────────────────────────────────────
graph_builder = StateGraph(AgentState)

graph_builder.add_node("reasoning", reasoning_node)
graph_builder.add_node("calculator", calculator_node)
graph_builder.add_node("search", search_node)
graph_builder.add_node("answer", answer_node)

graph_builder.set_entry_point("reasoning")

graph_builder.add_conditional_edges(
    "reasoning", route,
    {"calculator": "calculator", "search": "search", "answer": "answer"}
)

graph_builder.add_edge("calculator", "answer")
graph_builder.add_edge("search", "answer")
graph_builder.add_edge("answer", END)


# ── CHECKPOINTING SETUP ────────────────────────────────────
conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
memory = SqliteSaver(conn)
agent = graph_builder.compile(checkpointer=memory)

print("LangGraph agent loaded — checking memory from previous run...")
print("="*60)


# ── RUN AGENT ──────────────────────────────────────────────
def chat(user_message: str, session_id: str = "default") -> str:
    print(f"\nUSER: {user_message}")

    config = {"configurable": {"thread_id": session_id}}

    initial_state = {
        "messages": [HumanMessage(content=user_message)],
        "tool_result": "",
        "next_action": ""
    }

    final_state = agent.invoke(initial_state, config=config)

    ai_messages = [m for m in final_state["messages"] if isinstance(m, AIMessage)]
    answer = ai_messages[-1].content if ai_messages else "No answer"

    print(f"AGENT: {answer}")
    return answer


# ── EXPERIMENT — does it remember from the PREVIOUS run? ───
if __name__ == "__main__":

    print("\nAsking session_1 if it remembers — WITHOUT running the intro first:")
    chat("Do you remember my name?", "session_1")

    print("\nAsking session_1 what math result it calculated before:")
    chat("What was the math result I asked about before?", "session_1")

    print("\nAsking session_2 — should know nothing:")
    chat("Do you remember my name?", "session_2")