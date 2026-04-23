# AutoStream AI Sales Agent

A conversational sales agent that answers pricing questions, handles refund and support queries, and collects lead info — built with Python, LangGraph, GPT-4o-mini, and runs in the terminal.

---

## 1. How to Run Locally

**What you need:**
- Python 3.9 or above
- An OpenAI API key

**Steps:**

```bash
# Step 1 — Install packages
pip install langgraph langchain langchain-openai python-dotenv

# Step 2 — Create a file called apikey.env and add your key inside it
OPENAI_API_KEY=your_key_here

# Step 3 — Run the agent
python agent.py
```

The agent will start in your terminal and greet you automatically.

**Useful commands while chatting:**
- Type `memory` — to see the last 6 turns of conversation
- Type `quit` — to exit

> Make sure `knowledge_base.json` is in the same folder as `agent.py`.
> It holds all the pricing and policy data the agent reads from.

---

## 2. Architecture Explanation

### Why I chose LangGraph

I used LangGraph because it lets me break the agent's logic into small, separate steps called **nodes** instead of writing one big messy function. Each node has one job:

- **detect_node** — reads the user's message and figures out what they want
- **kb_node** — answers pricing, refund, and support questions from the JSON file
- **llm_node** — uses GPT-4o-mini for anything the knowledge base cannot answer
- **lead_node** — runs the signup flow, collecting name → email → platform one step at a time
- **memory_node** — saves the conversation after every message

A `route()` function reads the detected intent and decides which node to go to next. This makes the flow very easy to follow, test, and extend. If I want to add a new feature, I just add a new node — I do not have to touch the existing logic.

```
User message
     ↓
detect_node → route()
                 ↓
     ┌───────────┼───────────┐
     ↓           ↓           ↓
  kb_node    llm_node    lead_node
     └───────────┼───────────┘
                 ↓
           memory_node
                 ↓
               END
```

### How state is managed

All conversation data lives in one object called `AgentState`. It holds the chat history, the detected intent, the lead details collected so far, the current signup step, and the latest response. This object travels through every node and gets updated along the way.

LangGraph's built-in `MemorySaver` automatically saves this state between messages using a `thread_id` — basically a session ID. So the agent always remembers what was said in the last 6 turns without me needing to manage any database or memory manually.

---

## 3. WhatsApp Deployment via Webhooks

### How it works in simple terms

WhatsApp sends your server a message every time a user texts your number. Your server reads that message, passes it to the agent, and sends the reply back. This connection is called a **webhook** — WhatsApp knocks on your server's door every time something happens.

### Step by step

**Step 1 — Create a Meta Developer account**

Go to [developers.facebook.com](https://developers.facebook.com), create an app, and enable the WhatsApp Business API. You will get a token and a phone number ID.

**Step 2 — Build the webhook endpoint**

```python
from fastapi import FastAPI, Request
from agent import build_graph

api      = FastAPI()
graph    = build_graph()
sessions = {}  # one session per user phone number

@api.post("/webhook")
async def receive_message(request: Request):
    data  = await request.json()
    msg   = data["entry"][0]["changes"][0]["value"]["messages"][0]
    phone = msg["from"]          # user's phone number = their session ID
    text  = msg["text"]["body"]  # what they typed

    # first time this user is texting — create a fresh session
    if phone not in sessions:
        sessions[phone] = {
            "messages": [], "intent": None,
            "lead": {"name": None, "email": None, "platform": None},
            "lead_step": None, "lead_saved": False,
            "response": None, "user_input": text,
        }
    else:
        sessions[phone]["user_input"] = text

    # run the agent
    config = {"configurable": {"thread_id": phone}}
    result = graph.invoke(sessions[phone], config)
    sessions[phone] = result

    # send reply back to the user on WhatsApp
    send_reply(phone, result["response"])
    return {"status": "ok"}
```

**Step 3 — Send the reply back to WhatsApp**

```python
import requests, os

def send_reply(phone, message):
    requests.post(
        f"https://graph.facebook.com/v18.0/{os.environ['PHONE_NUMBER_ID']}/messages",
        headers={"Authorization": f"Bearer {os.environ['WHATSAPP_TOKEN']}"},
        json={
            "messaging_product": "whatsapp",
            "to": phone,
            "type": "text",
            "text": {"body": message}
        }
    )
```

**Step 4 — Verify the webhook with Meta**

Meta sends a test `GET` request to confirm your server is real before activating:

```python
@api.get("/webhook")
def verify(hub_mode: str, hub_verify_token: str, hub_challenge: str):
    if hub_verify_token == os.environ["VERIFY_TOKEN"]:
        return int(hub_challenge)
    return {"error": "Invalid token"}
```

**Step 5 — Run and expose publicly**

```bash
# Install and run
pip install fastapi uvicorn
uvicorn webhook:api --host 0.0.0.0 --port 8000

# Use ngrok to make it reachable from the internet during testing
ngrok http 8000
# Copy the ngrok URL and paste it into Meta's webhook settings
```

### The key idea

Every user's phone number becomes their own `thread_id`. So if two people text the bot at the same time, they each get a completely separate conversation and lead flow — nothing gets mixed up.

For production, I would replace the in-memory `sessions` dictionary with Redis so data is not lost if the server restarts.

