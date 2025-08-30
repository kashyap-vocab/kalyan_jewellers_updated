from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage
from agent import graph
import time
import uuid
import traceback

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_headers=["*"],
    allow_methods=["*"]
)

# Short-term memory: { session_id: [messages] }
session_memory = {}

class ChatRequest(BaseModel):
    message: str
    session_id: str = None  # Optional: client can provide, otherwise server generates

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    start_time = time.time()
    session_id = request.session_id or str(uuid.uuid4())

    if session_id not in session_memory:
        session_memory[session_id] = []

    # Add user message to memory
    session_memory[session_id].append(HumanMessage(content=request.message))
    # Keep only last 10 messages
    session_memory[session_id] = session_memory[session_id][-10:]

    try:
        # --- Debug: Print messages being sent to agent ---
        print(f"\n[DEBUG] Session ID: {session_id}")
        print(f"[DEBUG] Messages to agent: {[m.content for m in session_memory[session_id]]}")

        # Invoke the agent safely
        try:
            result = graph.invoke({"messages": session_memory[session_id]})
        except Exception as e:
            latency = round(time.time() - start_time, 3)
            print("[ERROR] Agent invocation failed:")
            traceback.print_exc()
            return {
                "response": "Error invoking agent",
                "error": str(e),
                "latency": latency,
                "session_id": session_id
            }

        # Validate result
        if not result or "messages" not in result or len(result["messages"]) == 0:
            latency = round(time.time() - start_time, 3)
            print("[WARNING] Agent returned empty messages")
            return {
                "response": "Agent returned empty messages",
                "latency": latency,
                "session_id": session_id
            }

        # Get last AI message
        response = result["messages"][-1].content
        session_memory[session_id].append(AIMessage(content=response))

    except Exception as e:
        latency = round(time.time() - start_time, 3)
        print("[ERROR] Internal server error:")
        traceback.print_exc()
        return {
            "response": "Internal server error",
            "error": str(e),
            "latency": latency,
            "session_id": session_id
        }

    latency = round(time.time() - start_time, 3)
    print(f"[INFO] Response sent in {latency}s: {response}")
    return {
        "response": response,
        "latency": latency,
        "session_id": session_id
    }
