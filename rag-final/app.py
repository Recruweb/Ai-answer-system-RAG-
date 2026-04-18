import streamlit as st
from rag_pipeline import get_answer

st.set_page_config(page_title="RAG AI System")
st.title("🤖 AI Answer System (RAG)")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Input box (Enter = submit)
query = st.chat_input("Ask your question...")

if query:
    # user message save
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = get_answer(query)
            st.write(answer)

    # assistant message save
    st.session_state.messages.append({"role": "assistant", "content": answer})
