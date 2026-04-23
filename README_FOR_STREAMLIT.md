# AutoStream AI Sales Agent

A conversational sales chatbot that answers pricing questions, handles refund and support queries, and collects lead information — built with Python, LangGraph, GPT-4o-mini, and Streamlit.

---

## 1. How to Run Locally

**What you need:**
- Python 3.9 or above
- An OpenAI API key

**Steps:**

```bash
# Step 1 — Install packages
pip install streamlit langgraph langchain langchain-openai python-dotenv

# Step 2 — Create a file called apikey.env and add your key
OPENAI_API_KEY=your_key_here

# Step 3 — Run the app
python -m streamlit run app.py


The app will open in your browser at `http://localhost:8501`.

> Make sure `knowledge_base.json` is in the same folder. It holds all the pricing and policy data the agent reads from.

---

## 2. Architecture Explanation

### Why I chose LangGraph

I used LangGraph because I wanted the agent's logic to be clear and easy to follow. Instead of writing one big function with lots of `if/else` blocks, LangGraph lets me split the work into small steps called **nodes**:

- **detect_node** — figures out what the user wants (greeting, pricing, refund, etc.)
- **kb_node** — answers from the knowledge base JSON file
- **llm_node** — uses GPT-4o-mini for anything the KB can't answer
- **lead_node** — runs the name → email → platform signup flow
- **memory_node** — saves the conversation history after every message

A `route()` function decides which node to go to based on the intent. This makes the flow easy to read, debug, and extend — adding a new feature just means adding a new node.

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

Everything about the conversation lives in one object called `State`. It holds:

- `messages` — the last 6 turns of chat history
- `intent` — what the user wants (PRICING, BUY, etc.)
- `lead_data` — name, email, platform collected so far
- `lead_step` — which step of the signup flow we are on
- `lead_captured` — whether the lead has been saved
- `response` — the reply to send back to the user

This `State` object travels through every node and gets updated along the way. LangGraph's built-in `MemorySaver` automatically saves it between messages using a `thread_id` (like a session ID), so the agent always remembers the conversation. No external database needed for local use.

---

## 3. WhatsApp Deployment via Webhooks

### How it works in simple terms

WhatsApp sends your server a message every time a user texts your number. Your server reads that message, runs it through the agent, and sends the reply back. This connection between WhatsApp and your server is called a **webhook**.

### Step by step

**Step 1 — Set up a Meta Developer account**

Go to [developers.facebook.com](https://developers.facebook.com), create an app, and turn on the WhatsApp Business API. You will get a token and a phone number ID that you need to send messages.

**Step 2 — Build the webhook**

This is a small API that receives messages from WhatsApp and passes them to the agent:

```python
from fastapi import FastAPI, Request
from app import build_graph

api      = FastAPI()
graph    = build_graph()
sessions = {}  # stores one session per user

@api.post("/webhook")
async def receive_message(request: Request):
    data  = await request.json()
    msg   = data["entry"][0]["changes"][0]["value"]["messages"][0]
    phone = msg["from"]         # user's phone number = their session ID
    text  = msg["text"]["body"] # what they typed

    # create a new session if this is a new user
    if phone not in sessions:
        sessions[phone] = {
            "messages": [], "intent": None,
            "lead_data": {"name": None, "email": None, "platform": None},
            "lead_step": None, "lead_captured": False,
            "response": None, "response_intent": None,
            "user_input": text,
        }
    else:
        sessions[phone]["user_input"] = text

    # run the agent
    config = {"configurable": {"thread_id": phone}}
    result = graph.invoke(sessions[phone], config)
    sessions[phone] = result

    # send the reply back to the user on WhatsApp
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

Meta sends a test request to confirm your server is real. Handle it like this:

```python
@api.get("/webhook")
def verify(hub_mode: str, hub_verify_token: str, hub_challenge: str):
    if hub_verify_token == os.environ["VERIFY_TOKEN"]:
        return int(hub_challenge)
    return {"error": "Invalid token"}
```

**Step 5 — Run and expose it**

```bash
# Run the server
uvicorn webhook:api --host 0.0.0.0 --port 8000

# Use ngrok to make it publicly accessible for testing
ngrok http 8000
# Paste the ngrok URL into Meta's webhook settings
```

### The key idea

Every user's phone number becomes their own `thread_id`. So two people texting the bot at the same time get completely separate conversations — their lead flows and chat history never mix.

For a real production launch, I would replace the `sessions` dictionary with Redis so data is not lost if the server restarts.

