import queue
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from chatbot_backend import (
    chatbot,
    get_thread_state,
    retrieve_all_threads,
    submit_async_task,
)

# =========================== Theme & 3D Avatar Styling ===========================
st.set_page_config(page_title="Kortex", layout="wide")

st.markdown(
    """
    <style>
    /* Full-viewport gradient pinned so it stretches all the way down */
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: linear-gradient(180deg, #5BC0EB 0%, #A594F9 50%, #FF5E99 100%) fixed !important;
        min-height: 100vh !important;
        color: #111322 !important;
    }

    /* Strip default dark background from top header & ALL bottom chat input wrappers */
    [data-testid="stHeader"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"],
    [data-testid="stChatInput"] {
        background: transparent !important;
        background-color: transparent !important;
    }

    /* Dark charcoal sidebar matching the image's left edge */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
        background-color: #262730 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.12) !important;
    }

    /* Sidebar text in crisp white */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: #F8FAFC !important;
    }

    /* Main area text in deep midnight navy */
    [data-testid="stMainBlockContainer"] h1,
    [data-testid="stMainBlockContainer"] h2,
    [data-testid="stMainBlockContainer"] h3,
    [data-testid="stMainBlockContainer"] p,
    [data-testid="stMainBlockContainer"] span,
    [data-testid="stMainBlockContainer"] li,
    [data-testid="stCaptionContainer"] {
        color: #111322 !important;
    }

    /* Frosted glass chat bubbles */
    [data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.68) !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(255, 255, 255, 0.55) !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 24px rgba(17, 19, 34, 0.08) !important;
    }

    /* Sidebar buttons */
    [data-testid="stSidebar"] .stButton > button {
        background-color: #323440 !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #424554 !important;
        border-color: #5BC0EB !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #5BC0EB 0%, #FF5E99 100%) !important;
        color: #111322 !important;
        font-weight: 700 !important;
        border: none !important;
    }

    /* Clean frosted chat input pill without outer dark box */
    [data-testid="stChatInput"] > div {
        background: rgba(255, 255, 255, 0.85) !important;
        backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(255, 255, 255, 0.95) !important;
        border-radius: 16px !important;
        box-shadow: 0 6px 20px rgba(17, 19, 34, 0.12) !important;
    }
    [data-testid="stChatInput"] textarea {
        background: transparent !important;
        color: #111322 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #475569 !important;
    }

    /* --- 3D Floating Bot Avatar --- */
    .avatar-stage {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 12px;
        padding: 12px 18px;
        background: rgba(255, 255, 255, 0.35);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.5);
        width: fit-content;
    }
    .bot-3d-orb {
        width: 64px;
        height: 64px;
        border-radius: 50%;
        position: relative;
        background: radial-gradient(circle at 30% 28%, #ffffff 0%, #9be7ff 28%, #5BC0EB 62%, #2b3595 100%);
        box-shadow:
            inset -8px -10px 18px rgba(24, 18, 68, 0.55),
            inset 6px 6px 14px rgba(255, 255, 255, 0.85),
            0 12px 22px rgba(38, 39, 48, 0.32);
        display: flex;
        align-items: center;
        justify-content: center;
        animation: float3d 3.2s ease-in-out infinite;
    }
    .bot-visor {
        width: 44px;
        height: 22px;
        background: linear-gradient(180deg, #111322 0%, #262730 100%);
        border-radius: 12px;
        box-shadow: inset 0 2px 4px rgba(255, 255, 255, 0.25), 0 2px 6px rgba(0, 0, 0, 0.35);
        display: flex;
        align-items: center;
        justify-content: space-around;
        padding: 0 7px;
    }
    .bot-eye {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #FF5E99;
        box-shadow: 0 0 8px #FF5E99, 0 0 14px #5BC0EB;
        animation: blink3d 4s infinite;
    }
    @keyframes float3d {
        0%, 100% { transform: translateY(0px) rotate(-2deg); }
        50% { transform: translateY(-6px) rotate(2deg); }
    }
    @keyframes blink3d {
        0%, 94%, 100% { transform: scaleY(1); }
        97% { transform: scaleY(0.15); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)



# =========================== Utilities ===========================
def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    tid = str(thread_id)
    if tid not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(tid)


def reset_chat() -> None:
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id: str):
    state = get_thread_state(thread_id)
    values = getattr(state, "values", None) or {}
    return values.get("messages", [])


def format_history(messages) -> list[dict]:
    return [
        {
            "role": "user" if isinstance(m, HumanMessage) else "assistant",
            "content": m.content,
        }
        for m in messages
        if isinstance(m, (HumanMessage, AIMessage))
        and not getattr(m, "tool_calls", None)
        and m.content
    ]


def get_thread_label(thread_id: str) -> str:
    """Return a clean title from the first user message, or a short label."""
    if thread_id in st.session_state["thread_titles"]:
        return st.session_state["thread_titles"][thread_id]

    messages = load_conversation(thread_id)
    for m in messages:
        if isinstance(m, HumanMessage) and m.content:
            title = m.content.strip().replace("\n", " ")
            title = title[:28] + ("…" if len(title) > 28 else "")
            st.session_state["thread_titles"][thread_id] = title
            return title

    fallback = thread_id if len(thread_id) <= 12 else "New Conversation"
    st.session_state["thread_titles"][thread_id] = fallback
    return fallback


# ======================= Session Initialization ===================
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {}

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()
    add_thread(st.session_state["thread_id"])

if "message_history" not in st.session_state:
    existing = load_conversation(st.session_state["thread_id"])
    st.session_state["message_history"] = format_history(existing)


# ============================ Sidebar ============================
st.sidebar.title("LangGraph MCP Chatbot")
if st.sidebar.button("➕ New Chat", key="new_chat_btn", use_container_width=True):
    reset_chat()
    st.rerun()

st.sidebar.header("My Conversations")
for thread_id in st.session_state["chat_threads"][::-1]:
    is_active = thread_id == st.session_state["thread_id"]
    label = f"💬 {get_thread_label(thread_id)}"
    if st.sidebar.button(
        label,
        key=f"thread_{thread_id}",
        use_container_width=True,
        type="primary" if is_active else "secondary",
    ):
        st.session_state["thread_id"] = str(thread_id)
        messages = load_conversation(thread_id)
        st.session_state["message_history"] = format_history(messages)
        st.rerun()


# ============================ Main UI ============================
# 3D Floating Avatar Header
st.markdown(
    f"""
    <div class="avatar-stage">
        <div class="bot-3d-orb">
            <div class="bot-visor">
                <div class="bot-eye"></div>
                <div class="bot-eye"></div>
            </div>
        </div>
        <div>
            <div style="font-size: 1.25rem; font-weight: 700; color: #111322;">
                {get_thread_label(st.session_state["thread_id"])}
            </div>
            <div style="font-size: 0.85rem; color: #1e293b;">
                MCP AI Assistant • Web, Stocks, Math & Expenses
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

for message in st.session_state["message_history"]:
    avatar_icon = "🧑‍💻" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar_icon):
        st.markdown(message["content"])

user_input = st.chat_input("Type here")
if user_input:
    if not st.session_state["message_history"]:
        short_title = user_input.strip().replace("\n", " ")
        st.session_state["thread_titles"][st.session_state["thread_id"]] = (
            short_title[:28] + ("…" if len(short_title) > 28 else "")
        )

    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_input)

    config = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant", avatar="🤖"):
        status_holder = {"box": None}

        def ai_only_stream():
            event_queue: queue.Queue = queue.Queue()

