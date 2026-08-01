import streamlit as st
from backened import (
    chatbot, retrieve_all_threads, generate_title, save_thread_title, get_thread_title,
    ingest_pdf, thread_has_document, thread_document_metadata
)
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid

def generate_thread_id():
    return uuid.uuid4()

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={'configurable': {"thread_id": thread_id}})
    return state.values.get("messages", [])

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])

# ---------------- Sidebar ----------------
st.sidebar.title('Tweesail-ChatBot')

if st.sidebar.button('New Chat'):
    reset_chat()

# ---- PDF Upload section (naya) ----
st.sidebar.subheader("📄 Upload PDF")

if thread_has_document(thread_key):
    meta = thread_document_metadata(thread_key)
    st.sidebar.success(f"Using `{meta.get('filename')}` ({meta.get('chunks')} chunks)")
else:
    st.sidebar.info("No PDF uploaded yet for this chat.")

if "processed_pdfs" not in st.session_state:
    st.session_state["processed_pdfs"] = set()

uploaded_pdf = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])

pdf_signature = f"{thread_key}-{uploaded_pdf.name}" if uploaded_pdf else None

if uploaded_pdf and pdf_signature not in st.session_state["processed_pdfs"]:
    with st.sidebar.status("Indexing PDF…", expanded=True) as status_box:
        summary = ingest_pdf(
            uploaded_pdf.getvalue(),
            thread_id=thread_key,
            filename=uploaded_pdf.name,
        )
        status_box.update(label="✅ PDF indexed", state="complete", expanded=False)
    st.session_state["processed_pdfs"].add(pdf_signature)
    st.rerun()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    title = get_thread_title(thread_id) or str(thread_id)
    if st.sidebar.button(title, key=f"thread-{thread_id}"):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)
        temp_messages = []
        for msg in messages:
            role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
            temp_messages.append({'role': role, 'content': msg.content})
        st.session_state['message_history'] = temp_messages

# ---------------- Main chat UI ----------------
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('Type here')

if user_input:
    is_first_message = len(st.session_state['message_history']) == 0

    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}

    with st.chat_message('assistant'):
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})

    if is_first_message:
        title = generate_title(user_input)
        save_thread_title(st.session_state['thread_id'], title)