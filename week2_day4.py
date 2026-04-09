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


# ── SHARED STATE ───────────────────────────────────────────
class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    topic: str
    research_notes: str
    analysis: str
    final_report: str
    review: str                # NEW — reviewer agent writes here
    current_agent: str


# ── AGENT 1: MANAGER ──────────────────────────────────────
def manager_agent(state: ResearchState) -> ResearchState:
    print("\n[MANAGER AGENT] Breaking down the task...")

    messages = state["messages"]
    user_request = messages[-1].content

    response = llm.invoke([
        SystemMessage(content="""You are a research manager.
Your job is to take a user request and define a clear, specific research topic.
Extract the core topic from the request.
Reply with ONLY the topic — no extra words, no explanation."""),
        HumanMessage(content=f"User request: {user_request}")
    ])

    topic = response.content.strip()
    print(f"[MANAGER] Topic identified: {topic}")

    return {
        "messages": messages,
        "topic": topic,
        "research_notes": "",
        "analysis": "",
        "final_report": "",
        "review": "",
        "current_agent": "researcher"
    }


# ── AGENT 2: RESEARCHER ───────────────────────────────────
def researcher_agent(state: ResearchState) -> ResearchState:
    print("\n[RESEARCHER AGENT] Searching for information...")

    topic = state["topic"]

    try:
        search_result = search.run(topic)
        notes = search_result[:3000]
        print(f"[RESEARCHER] Found {len(notes)} characters of information")
    except Exception as e:
        notes = f"Search failed: {str(e)}. Using general knowledge."
        print(f"[RESEARCHER] Search failed — using LLM knowledge")

    response = llm.invoke([
        SystemMessage(content="""You are a research assistant.
Summarize the provided information into clear bullet-point notes.
Keep only the most relevant facts.
Format as: • fact one\n• fact two\n• fact three"""),
        HumanMessage(content=f"Topic: {topic}\n\nRaw information:\n{notes}")
    ])

    research_notes = response.content
    print(f"[RESEARCHER] Notes ready — {len(research_notes)} chars")

    return {
        "messages": state["messages"],
        "topic": topic,
        "research_notes": research_notes,
        "analysis": "",
        "final_report": "",
        "review": "",
        "current_agent": "analyst"
    }


# ── AGENT 3: ANALYST ──────────────────────────────────────
def analyst_agent(state: ResearchState) -> ResearchState:
    print("\n[ANALYST AGENT] Analyzing research notes...")

    topic = state["topic"]
    notes = state["research_notes"]

    response = llm.invoke([
        SystemMessage(content="""You are a senior analyst.
Given research notes on a topic, provide structured analysis.
Your analysis must include:
1. Key findings (most important facts)
2. Patterns or trends you notice
3. Implications or significance
4. Gaps or uncertainties in the data
Be concise and analytical — no fluff."""),
        HumanMessage(content=f"Topic: {topic}\n\nResearch notes:\n{notes}")
    ])

    analysis = response.content
    print(f"[ANALYST] Analysis ready — {len(analysis)} chars")

    return {
        "messages": state["messages"],
        "topic": topic,
        "research_notes": notes,
        "analysis": analysis,
        "final_report": "",
        "review": "",
        "current_agent": "writer"
    }


# ── AGENT 4: WRITER ───────────────────────────────────────
def writer_agent(state: ResearchState) -> ResearchState:
    print("\n[WRITER AGENT] Writing final report...")

    topic = state["topic"]
    notes = state["research_notes"]
    analysis = state["analysis"]

    response = llm.invoke([
        SystemMessage(content="""You are a professional report writer.
Write a clear, well-structured report based on the research notes and analysis.
Format:
## Topic: [topic name]

### Summary
[2-3 sentence overview]

### Key Findings
[bullet points of main facts]

### Analysis
[what this means, patterns, implications]

### Conclusion
[1-2 sentence takeaway]

Be professional, concise, and accurate."""),
        HumanMessage(content=f"""Topic: {topic}

Research notes:
{notes}

Analysis:
{analysis}

Write the final report.""")
    ])

    final_report = response.content
    print(f"[WRITER] Report ready — {len(final_report)} chars")

    return {
        "messages": state["messages"],
        "topic": topic,
        "research_notes": notes,
        "analysis": analysis,
        "final_report": final_report,
        "review": "",
        "current_agent": "reviewer"
    }


# ── AGENT 5: REVIEWER (Experiment 1) ──────────────────────
def reviewer_agent(state: ResearchState) -> ResearchState:
    print("\n[REVIEWER AGENT] Checking the report for gaps...")

    topic = state["topic"]
    final_report = state["final_report"]
    research_notes = state["research_notes"]

    response = llm.invoke([
        SystemMessage(content="""You are a senior editor and fact-checker.
Your job is to review a research report and identify:
1. Any factual gaps — important facts from the notes that are missing from the report
2. Any unclear sections — parts that are confusing or need more detail
3. Overall quality — is the report complete and accurate?

Format your review as:
GAPS: [list any missing facts, or "None found"]
UNCLEAR: [list any unclear sections, or "None found"]
QUALITY: [one sentence overall assessment]"""),
        HumanMessage(content=f"""Topic: {topic}

Original research notes:
{research_notes}

Report to review:
{final_report}

Review this report.""")
    ])

    review = response.content
    print(f"[REVIEWER] Review complete — {len(review)} chars")
    print(f"[REVIEWER] Review content:\n{review}")

    return {
        "messages": state["messages"] + [AIMessage(content=final_report)],
        "topic": topic,
        "research_notes": research_notes,
        "analysis": state["analysis"],
        "final_report": final_report,
        "review": review,
        "current_agent": "done"
    }


# ── ROUTING FUNCTION ──────────────────────────────────────
def route_agents(state: ResearchState) -> str:
    agent = state["current_agent"]
    if agent == "researcher":
        return "researcher"
    elif agent == "analyst":
        return "analyst"
    elif agent == "writer":
        return "writer"
    elif agent == "reviewer":
        return "reviewer"
    else:
        return END


# ── BUILD THE MULTI-AGENT GRAPH ───────────────────────────
graph_builder = StateGraph(ResearchState)

graph_builder.add_node("manager", manager_agent)
graph_builder.add_node("researcher", researcher_agent)
graph_builder.add_node("analyst", analyst_agent)
graph_builder.add_node("writer", writer_agent)
graph_builder.add_node("reviewer", reviewer_agent)

graph_builder.set_entry_point("manager")

graph_builder.add_conditional_edges(
    "manager",
    route_agents,
    {
        "researcher": "researcher",
        "analyst": "analyst",
        "writer": "writer",
        "reviewer": "reviewer",
        END: END
    }
)

graph_builder.add_conditional_edges(
    "researcher",
    route_agents,
    {"analyst": "analyst", END: END}
)

graph_builder.add_conditional_edges(
    "analyst",
    route_agents,
    {"writer": "writer", END: END}
)

graph_builder.add_conditional_edges(
    "writer",
    route_agents,
    {"reviewer": "reviewer", END: END}
)

graph_builder.add_edge("reviewer", END)

multi_agent = graph_builder.compile()

print("Multi-agent research system ready!")
print("Agents: Manager → Researcher → Analyst → Writer → Reviewer")
print("=" * 60)


# ── RUN THE SYSTEM ────────────────────────────────────────
def research(topic: str) -> str:
    print(f"\nUSER REQUEST: {topic}")
    print("=" * 60)

    initial_state = {
        "messages": [HumanMessage(content=topic)],
        "topic": "",
        "research_notes": "",
        "analysis": "",
        "final_report": "",
        "review": "",
        "current_agent": ""
    }

    final_state = multi_agent.invoke(initial_state)

    # ── Experiment 2 — print what each agent contributed ──
    print("\n" + "=" * 60)
    print("WHAT EACH AGENT PRODUCED:")
    print("=" * 60)

    print("\n[RESEARCH NOTES — from Researcher agent]:")
    print(final_state["research_notes"][:300])
    print("... (truncated)")

    print("\n[ANALYSIS — from Analyst agent]:")
    print(final_state["analysis"][:300])
    print("... (truncated)")

    print("\n[REVIEWER FEEDBACK — from Reviewer agent]:")
    print(final_state["review"])

    print("\n[FINAL REPORT — from Writer agent]:")
    print(final_state["final_report"])

    return final_state["final_report"]


# ── TEST IT ───────────────────────────────────────────────
if __name__ == "__main__":

    print("\nTest 1 — Research a technical topic:")
    report1 = research("What skills should a fresher AI engineer have to get hired in 2026?")
    print("\n\nTest 2 — Research a current topic:")
    report2 = research("What are the latest developments in open source LLMs?")