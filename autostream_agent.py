import os
import re
import json
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, List, Optional

load_dotenv("apikey.env")

# ---------- load knowledge base ----------

with open("knowledge_base.json", "r") as f:
    KB = json.load(f)

print("✔ Knowledge base loaded")

# - LLM setup 

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.environ.get("OPENAI_API_KEY"),
    temperature=0.3
)

#  helpers -

def mock_lead_capture(name, email, platform):
    print(f"Lead captured successfully: {name}, {email}, {platform}")


def valid_email(email):
    return bool(re.match(r"[^@]+@[^@]+\.[^@]+", email))


def detect_intent(text):
    t = text.lower()
    if any(w in t for w in ["hi", "hello", "hey"]):
        return "GREETING"
    if any(w in t for w in ["price", "plan", "cost", "pricing", "how much"]):
        return "PRICING"
    if any(w in t for w in ["refund", "cancel", "money back"]):
        return "REFUND"
    if any(w in t for w in ["support", "help", "contact"]):
        return "SUPPORT"
    if any(w in t for w in ["buy", "signup", "sign up", "start", "get started"]):
        return "BUY"
    return "UNKNOWN"


def get_pricing():
    pricing = KB.get("pricing", {})
    if not pricing:
        return None
    lines = ["Here are our plans:\n"]
    for plan in pricing.values():
        lines.append(f"{plan['name']} - {plan['price']}")
        for f in plan.get("features", []):
            lines.append(f"  - {f}")
        lines.append("")
    return "\n".join(lines).strip()


def get_policy(topic):
    policies = KB.get("policies", {})
    if topic == "REFUND":
        return policies.get("refund")
    if topic == "SUPPORT":
        return policies.get("support")
    return None


def build_system_prompt():
    """Build system prompt with KB context so LLM knows the product."""
    pricing_text = get_pricing() or "No pricing info available."
    refund = KB.get("policies", {}).get("refund", "")
    support = KB.get("policies", {}).get("support", "")
    return f"""You are AutoStream's friendly AI sales agent.

Product Knowledge:
{pricing_text}

Refund Policy: {refund}
Support Policy: {support}

Rules:
- Answer questions about AutoStream plans, pricing, and policies only.
- If the user wants to sign up or buy, say: "Great! Let me collect your details." and nothing else.
- Keep responses short and helpful.
- If you don't know something, say so honestly."""


# ---------- LangGraph state ----------

class AgentState(TypedDict):
    messages: List               # full conversation history (LangChain message objects)
    intent: Optional[str]        # detected intent
    lead: dict                   # collected lead data
    lead_step: Optional[str]     # current step in lead flow: name / email / platform / done
    lead_saved: bool             # whether lead has been captured
    response: Optional[str]      # final response to show user
    user_input: str              # latest user message


#  graph nodes -

def detect_node(state: AgentState) -> AgentState:
    """Detect intent from user input."""
    state["intent"] = detect_intent(state["user_input"])
    return state


def kb_node(state: AgentState) -> AgentState:
    """Handle PRICING, REFUND, SUPPORT from knowledge base."""
    intent = state["intent"]

    if intent == "GREETING":
        state["response"] = "Hey! Welcome to AutoStream! Ask me about our plans or type 'start' to sign up."

    elif intent == "PRICING":
        state["response"] = get_pricing() or "No pricing info available right now."

    elif intent in ("REFUND", "SUPPORT"):
        state["response"] = get_policy(intent) or "Please contact our support team."

    return state


def llm_node(state: AgentState) -> AgentState:
    """Use LLM with memory for UNKNOWN or general questions."""
    # build message history for LLM (last 6 turns kept in state["messages"])
    history = state["messages"][-6:]
    messages = [SystemMessage(content=build_system_prompt())] + history + [
        HumanMessage(content=state["user_input"])
    ]
    response = llm.invoke(messages)
    state["response"] = response.content
    return state


def lead_node(state: AgentState) -> AgentState:
    """Handle lead collection flow step by step."""
    user_input = state["user_input"]
    step = state["lead_step"]

    if step is None or step == "start":
        state["lead_step"] = "name"
        state["response"] = "Great! What's your name?"

    elif step == "name":
        state["lead"]["name"] = user_input
        state["lead_step"] = "email"
        state["response"] = "Nice! What's your email?"

    elif step == "email":
        if not valid_email(user_input):
            state["response"] = "That doesn't look like a valid email. Please try again."
        else:
            state["lead"]["email"] = user_input
            state["lead_step"] = "platform"
            state["response"] = "Which platform do you create on? (YouTube, Instagram, etc.)"

    elif step == "platform":
        state["lead"]["platform"] = user_input
        state["lead_step"] = "done"
        if not state["lead_saved"]:
            mock_lead_capture(state["lead"]["name"], state["lead"]["email"], state["lead"]["platform"])
            state["lead_saved"] = True
        state["response"] = "You're all set! We'll be in touch soon. 🎉"

    return state


def memory_node(state: AgentState) -> AgentState:
    """Append latest turn to message history (keeps last 6 turns)."""
    state["messages"].append(HumanMessage(content=state["user_input"]))
    state["messages"].append(AIMessage(content=state["response"] or ""))
    if len(state["messages"]) > 12:          # 6 turns = 12 messages
        state["messages"] = state["messages"][-12:]
    return state


#  routing 

def route(state: AgentState) -> str:
    """Route to the right node based on intent and lead step."""
    # if mid lead-collection flow, always go to lead node
    if state["lead_step"] and state["lead_step"] not in ("done", None) :
        return "lead"
    # new BUY intent
    if state["intent"] == "BUY" and not state["lead_saved"]:
        return "lead"
    # known KB intents
    if state["intent"] in ("GREETING", "PRICING", "REFUND", "SUPPORT"):
        return "kb"
    # backLLM
    return "llm"


#  build graph

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("detect", detect_node)
    graph.add_node("kb", kb_node)
    graph.add_node("llm", llm_node)
    graph.add_node("lead", lead_node)
    graph.add_node("memory", memory_node)

    graph.set_entry_point("detect")

    graph.add_conditional_edges("detect", route, {
        "kb": "kb",
        "llm": "llm",
        "lead": "lead",
    })

    # 
    graph.add_edge("kb", "memory")
    graph.add_edge("llm", "memory")
    graph.add_edge("lead", "memory")
    graph.add_edge("memory", END)

    # y
    memory = MemorySaver()
    return graph.compile(checkpointer=memory)


#  main 

def main():
    print("=" * 40)
    print("  AutoStream AI Sales Agent")
    print("  Powered by LangGraph + GPT-4o-mini")
    print("=" * 40)

    app = build_graph()

    # thread_id keeps conversation state persistent across turns
    config = {"configurable": {"thread_id": "session-1"}}

    # initial state
    state: AgentState = {
        "messages": [],
        "intent": None,
        "lead": {"name": None, "email": None, "platform": None},
        "lead_step": None,
        "lead_saved": False,
        "response": None,
        "user_input": "hello",
    }

    result = app.invoke(state, config)
    print(f"\nAutoStream: {result['response']}")

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue

        if user_input.lower() == "quit":
            break

        if user_input.lower() == "memory":
            for msg in result["messages"]:
                role = "User" if isinstance(msg, HumanMessage) else "Agent"
                print(f"{role}: {msg.content}")
            continue

        # update state with new input, carry forward lead data
        result["user_input"] = user_input
        result = app.invoke(result, config)

        print(f"\nAutoStream: {result['response']}")
        if result.get("lead_step") and result["lead_step"] != "done":
            print(f"[Step: {result['lead_step']}]")
        if result["lead_saved"]:
            print("[Lead captured]")


if __name__ == "__main__":
    main()