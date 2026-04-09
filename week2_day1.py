import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

load_dotenv()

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
    print(f"\n--- ENTERING: reasoning_node ---")
    print(f"    last message: {state['messages'][-1].content[:60]}")

    messages = state["messages"]
    last_message = messages[-1].content

    system = """You are an AI assistant with three tools: Calculator, WebSearch, and JokeTeller.
Decide what to do based on the user's message.
Reply with EXACTLY one of these:
- USE_CALCULATOR: <math expression>
- USE_WEBSEARCH: <search query>
- TELL_JOKE: <topic>
- ANSWER_DIRECTLY: <your answer>"""

    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=f"User message: {last_message}")
    ])

    decision = response.content.strip()
    print(f"    decision: {decision[:60]}")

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
    elif decision.startswith("TELL_JOKE:"):
        return {
            "messages": messages,
            "tool_result": decision.replace("TELL_JOKE:", "").strip(),
            "next_action": "joke"
        }
    else:
        return {
            "messages": messages,
            "tool_result": decision.replace("ANSWER_DIRECTLY:", "").strip(),
            "next_action": "answer"
        }


def calculator_node(state: AgentState) -> AgentState:
    print(f"\n--- ENTERING: calculator_node ---")
    print(f"    expression: {state['tool_result']}")

    expression = state["tool_result"]
    result = calculator(expression)
    print(f"    result: {result}")

    return {
        "messages": state["messages"],
        "tool_result": result,
        "next_action": "answer"
    }


def search_node(state: AgentState) -> AgentState:
    print(f"\n--- ENTERING: search_node ---")
    print(f"    query: {state['tool_result']}")

    query = state["tool_result"]
    try:
        result = search.run(query)
        print(f"    search returned {len(result)} characters")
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


def joke_node(state: AgentState) -> AgentState:
    print(f"\n--- ENTERING: joke_node ---")
    print(f"    joke topic: {state['tool_result']}")

    messages = state["messages"]
    topic = state["tool_result"]

    response = llm.invoke([
        HumanMessage(content=f"Tell me one short funny joke related to: {topic}")
    ])

    return {
        "messages": messages,
        "tool_result": response.content,
        "next_action": "answer"
    }


def answer_node(state: AgentState) -> AgentState:
    print(f"\n--- ENTERING: answer_node ---")
    print(f"    tool_result: {state['tool_result'][:60] if state['tool_result'] else 'None'}")

    messages = state["messages"]
    tool_result = state["tool_result"]
    last_message = messages[-1].content

    if tool_result and not tool_result.startswith("ANSWER_DIRECTLY"):
        prompt = f"""User asked: {last_message}
Tool result: {tool_result}
Give a clear, friendly final answer using this result."""
        response = llm.invoke([HumanMessage(content=prompt)])
        final_answer = response.content
    else:
        final_answer = tool_result

    print(f"    final answer: {final_answer[:60]}")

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
    elif action == "joke":
        return "joke"
    else:
        return "answer"


# ── BUILD GRAPH ────────────────────────────────────────────
graph_builder = StateGraph(AgentState)

graph_builder.add_node("reasoning", reasoning_node)
graph_builder.add_node("calculator", calculator_node)
graph_builder.add_node("search", search_node)
graph_builder.add_node("joke", joke_node)
graph_builder.add_node("answer", answer_node)

graph_builder.set_entry_point("reasoning")

graph_builder.add_conditional_edges(
    "reasoning",
    route,
    {
        "calculator": "calculator",
        "search": "search",
        "joke": "joke",
        "answer": "answer"
    }
)

graph_builder.add_edge("calculator", "answer")
graph_builder.add_edge("search", "answer")
graph_builder.add_edge("joke", "answer")
graph_builder.add_edge("answer", END)

agent = graph_builder.compile()

print("LangGraph agent ready — now with 3 tools!")
print("="*60)


# ── RUN AGENT ──────────────────────────────────────────────
def run_agent(user_message: str) -> str:
    print(f"\nUSER: {user_message}")

    initial_state = {
        "messages": [HumanMessage(content=user_message)],
        "tool_result": "",
        "next_action": ""
    }

    final_state = agent.invoke(initial_state)

    ai_messages = [m for m in final_state["messages"] if isinstance(m, AIMessage)]
    answer = ai_messages[-1].content if ai_messages else "No answer"

    print(f"\nFINAL ANSWER: {answer}")
    print("="*60)
    return answer


# ── TESTS ──────────────────────────────────────────────────
if __name__ == "__main__":

    print("\nTest 1 — Direct answer:")
    run_agent("What is your name?")

    print("\nTest 2 — Calculator:")
    run_agent("What is 1547 multiplied by 38?")

    print("\nTest 3 — Web search:")
    run_agent("What is the latest news about artificial intelligence?")

    print("\nTest 4 — Joke node:")
    run_agent("Tell me a joke about Python programming")

    print("\nTest 5 — Multi-step distance:")
    run_agent("A train travels at 120 km/h for 2.5 hours. What is the distance in km?")

    print("\nTest 6 — Convert to miles:")
    run_agent("If the distance is 300 km, how many miles is that? Use 1 km = 0.621 miles")