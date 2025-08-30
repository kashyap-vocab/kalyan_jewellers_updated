import streamlit as st
import requests
import time

st.set_page_config(page_title="FastAPI Chat Client", page_icon="💬", layout="wide")
st.title("🌐 Chat with FastAPI Agent")
st.write("This is a simple frontend for testing your FastAPI agent globally.")

# Initialize chat history
if "history" not in st.session_state:
    st.session_state.history = []

# Chat input form
with st.form(key="chat_form", clear_on_submit=True):
    user_input = st.text_input("Type your message here...")
    submit_button = st.form_submit_button(label="Send")

# Handle new submission
if submit_button and user_input.strip() != "":
    # Append user message
    st.session_state.history.append({"role": "user", "content": user_input})
    
    # Temporary placeholder for typing
    placeholder = st.empty()
    placeholder.text("Agent is typing...")

    try:
        start_time = time.time()
        response = requests.post(
            "http://27.111.72.53:5000/chat",
            json={"message": user_input},
            timeout=30
        )
        latency = round(time.time() - start_time, 3)

        if response.status_code == 200:
            data = response.json()
            agent_message = data.get("response", "No response")
        else:
            agent_message = f"Error: {response.status_code}"

    except Exception as e:
        agent_message = f"Request failed: {str(e)}"

    # Append agent message
    st.session_state.history.append({"role": "agent", "content": agent_message})

    # Clear placeholder
    placeholder.empty()

# Display chat history in **reverse order** (latest on top)
for msg in reversed(st.session_state.history):
    if msg["role"] == "user":
        with st.container():
            st.markdown(
                f"""
                <div style='text-align: right; margin: 10px;'>
                    <span style='background-color:#DCF8C6; padding:10px 15px; border-radius:15px; display:inline-block; max-width:80%;'>
                        {msg['content']}
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        with st.container():
            st.markdown(
                f"""
                <div style='text-align: left; margin: 10px;'>
                    <span style='background-color:#F1F0F0; padding:10px 15px; border-radius:15px; display:inline-block; max-width:80%;'>
                        {msg['content']}
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )
