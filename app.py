import streamlit as st
from uuid import uuid4
from orchestrator import run_customer_support
from ingest_faqs import main as ingest_faqs  # ✅ import function from ingest_faqs.py
from config import load_keys

# --- Load API keys ---
load_keys()

# --- Ingest default FAQs on first run ---
if "ingested" not in st.session_state:
    ingest_faqs()
    st.session_state["ingested"] = True

# --- Session id for memory ---
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid4())

# --- Streamlit UI setup ---
st.set_page_config(page_title="Customer Support Chatbot", page_icon="🤖")
st.title("🤖 Customer Support Multi-Agent Chatbot")
st.caption("FAQ (Pinecone) • Real-time tools • Memory")

# --- Chat messages UI ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for role, content in st.session_state.messages:
    with st.chat_message(role):
        st.markdown(content)

# Input box
prompt = st.chat_input(
    "Ask about FAQs, or try: 'Weather in Lahore', 'AAPL price', 'Refund policy (3 bullets)'"
)

if prompt:
    # Show user message
    st.session_state.messages.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate assistant reply
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            reply = run_customer_support(
                prompt, session_id=st.session_state["session_id"]
            )
            st.markdown(reply)

    st.session_state.messages.append(("assistant", reply))
