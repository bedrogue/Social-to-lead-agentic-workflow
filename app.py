import os
import re
import json
import copy
import streamlit as st
from dotenv import load_dotenv
from typing import TypedDict, List, Optional
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

st.set_page_config(page_title="AutoStream Agent", page_icon="▶️", layout="centered")

load_dotenv("apikey.env")

with open("knowledge_base.json", "r") as f:
    KB = json.load(f)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.environ.get("OPENAI_API_KEY"),
    temperature=0.3
)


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
    lines = ["Here are our plans:\n"]
    for plan in pricing.values():
        lines.append(f"**{plan['name']} — {plan['price']}**")
        for f in plan.get("features", []):
            lines.append(f"- {f}")
        lines.append("")
    return "\n".join(lines).strip()


def get_policy(topic):
    policies = KB.get("policies", {})
    if topic == "REFUND":
        return policies.get("refund")
    if topic == "SUPPORT":
        return policies.get("support")
    return None


def get_system_prompt():
    return f"""You are AutoStream's friendly AI sales agent.

Pricing:
{get_pricing()}

Refund Policy: {KB.get("policies", {}).get("refund", "")}
Support Policy: {KB.get("policies", {}).get("support", "")}

Rules:
- Only answer questions about AutoStream plans, pricing, and policies.
- Keep responses short and helpful.
- If you don't know something, say so honestly."""


class AgentState(TypedDict):
    messages: List
    intent: Optional[str]
    lead: dict
    lead_step: Optional[str]
    lead_saved: bool
    response: Optional[str]
    user_input: str


def detect_node(state):
    state["intent"] = detect_intent(state["user_input"])
    return state


def kb_node(state):
    intent = state["intent"]
    if intent == "GREETING":
        state["response"] = "Hey! Welcome to AutoStream! Ask me about our plans or type 'start' to sign up."
    elif intent == "PRICING":
        state["response"] = get_pricing()
    elif intent in ("REFUND", "SUPPORT"):
        state["response"] = get_policy(intent) or "Please contact our support team."
    return state


def llm_node(state):
    messages = [SystemMessage(content=get_system_prompt())] + state["messages"][-6:] + [
        HumanMessage(content=state["user_input"])
    ]
    state["response"] = llm.invoke(messages).content
    return state


def lead_node(state):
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
        state["lead_saved"] = True
        print(f"Lead saved: {state['lead']}")
        state["response"] = "You're all set! We'll be in touch soon. 🎉"

    return state


def memory_node(state):
    state["messages"].append(HumanMessage(content=state["user_input"]))
    state["messages"].append(AIMessage(content=state["response"] or ""))
    if len(state["messages"]) > 12:
        state["messages"] = state["messages"][-12:]
    return state


def route(state):
    if state["lead_step"] and state["lead_step"] not in ("done", None):
        return "lead"
    if state["intent"] == "BUY" and not state["lead_saved"]:
        return "lead"
    if state["intent"] in ("GREETING", "PRICING", "REFUND", "SUPPORT"):
        return "kb"
    return "llm"


@st.cache_resource
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("detect", detect_node)
    graph.add_node("kb", kb_node)
    graph.add_node("llm", llm_node)
    graph.add_node("lead", lead_node)
    graph.add_node("memory", memory_node)

    graph.set_entry_point("detect")
    graph.add_conditional_edges("detect", route, {"kb": "kb", "llm": "llm", "lead": "lead"})

    graph.add_edge("kb", "memory")
    graph.add_edge("llm", "memory")
    graph.add_edge("lead", "memory")
    graph.add_edge("memory", END)

    return graph.compile(checkpointer=MemorySaver())


INTENT_BADGE = {
    "GREETING": "💬 Greeting",
    "PRICING":  "🔍 Pricing Inquiry",
    "REFUND":   "💸 Refund Policy",
    "SUPPORT":  "🛎 Support",
    "BUY":      "🔥 Hot Lead",
    "UNKNOWN":  "🤖 AI Response",
}

EMPTY_STATE = {
    "messages": [],
    "intent": None,
    "lead": {"name": None, "email": None, "platform": None},
    "lead_step": None,
    "lead_saved": False,
    "response": None,
    "user_input": "hello",
}


def main():
    app = build_graph()

    if "state" not in st.session_state:
        st.session_state.state = copy.deepcopy(EMPTY_STATE)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "started" not in st.session_state:
        st.session_state.started = False
    if "thread" not in st.session_state:
        st.session_state.thread = "session-1"

    cfg = {"configurable": {"thread_id": st.session_state.thread}}
    state = st.session_state.state

    st.markdown("""
    <div style='text-align:center; padding:10px 0 4px'>
        <h1 style='font-size:2rem; margin-bottom:0'>▶️ AutoStream</h1>
        <p style='color:gray; margin-top:4px'>AI Sales Agent — Powered by LangGraph + GPT-4o-mini</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.info("**Basic** — $29/mo")
    c2.success("**Pro** — $79/mo")
    if state["lead_saved"]:
        c3.success("✅ Lead Captured!")
    else:
        c3.warning("⏳ Lead Pending")
    st.divider()

    with st.sidebar:
        st.markdown("### 📋 Lead Tracker")
        d = state["lead"]
        st.markdown(f"**Name:** {d['name'] or '—'}")
        st.markdown(f"**Email:** {d['email'] or '—'}")
        st.markdown(f"**Platform:** {d['platform'] or '—'}")

        st.divider()
        st.markdown("### 🧠 Conversation Memory")
        memory_text = "\n".join(
            ("User" if isinstance(m, HumanMessage) else "Agent") + ": " + m.content
            for m in state["messages"]
        ) or "No history yet."
        st.text_area("Last 6 turns", value=memory_text, height=160, disabled=True)

        st.divider()
        st.markdown("### 💡 Quick Prompts")
        for prompt in ["Hi!", "Tell me about pricing", "I want to sign up!", "What is the Pro plan?", "Do you have refunds?"]:
            if st.button(prompt, use_container_width=True):
                st.session_state["quick"] = prompt

        st.divider()
        if st.button("🔄 Reset Session", use_container_width=True):
            st.session_state.state = copy.deepcopy(EMPTY_STATE)
            st.session_state.messages = []
            st.session_state.started = False
            st.session_state.thread = "session-reset"
            st.rerun()

    if not st.session_state.started:
        result = app.invoke(copy.deepcopy(EMPTY_STATE), cfg)
        st.session_state.state = result
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["response"],
            "intent": result["intent"],
        })
        st.session_state.started = True

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                st.caption(INTENT_BADGE.get(msg.get("intent", ""), "🤖 AI Response"))
            st.markdown(msg["content"])

    user_input = (
        st.chat_input("Ask about pricing, plans, or type 'start' to sign up...")
        or st.session_state.pop("quick", None)
    )

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        state = st.session_state.state
        state["user_input"] = user_input
        result = app.invoke(state, cfg)
        st.session_state.state = result

        with st.chat_message("assistant"):
            st.caption(INTENT_BADGE.get(result["intent"], "🤖 AI Response"))
            st.markdown(result["response"])

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["response"],
            "intent": result["intent"],
        })

        if result["lead_saved"]:
            st.success("🎉 Lead captured!")

        st.rerun()


if __name__ == "__main__":
    main()