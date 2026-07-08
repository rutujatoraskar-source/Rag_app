import streamlit as st
import os
import json
import time


from utils.embedding import get_embedding_model
from utils.vectorstore import load_vectorstore
from utils.llm import get_llm
from utils.prompt import create_prompt



# ---------------------------
# Page Config
# ---------------------------

st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="wide"
)



# ---------------------------
# CSS
# ---------------------------

st.markdown(
"""
<style>

.main{
background:#0E1117;
}

.stChatMessage{
border-radius:15px;
}

</style>

""",
unsafe_allow_html=True
)



# ---------------------------
# Session Memory
# ---------------------------

if "messages" not in st.session_state:

    st.session_state.messages=[]



if "sources" not in st.session_state:

    st.session_state.sources=[]



# ---------------------------
# Load RAG Components
# ---------------------------

@st.cache_resource
def load_system():


    embedding=get_embedding_model()


    db=load_vectorstore(
        embedding
    )


    retriever=db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k":5
        }
    )


    llm=get_llm()


    return retriever,llm,db



retriever,llm,db=load_system()



# ---------------------------
# Sidebar
# ---------------------------

with st.sidebar:

    st.title("📚 RAG Control Panel")

    st.divider()

    st.subheader("Database")

    st.metric("Chunks", db._collection.count())
    st.metric("Embedding", "MiniLM")
    st.metric("LLM", "Ollama")

    st.divider()

    st.subheader("Loaded Documents")

    DOCUMENTS_PATH = r"D:\RAG_g\RAG_g\documents"

    if os.path.exists(DOCUMENTS_PATH):

        pdf_files = [
            file for file in os.listdir(DOCUMENTS_PATH)
            if file.lower().endswith(".pdf")
        ]

        if pdf_files:

            st.success(f"{len(pdf_files)} PDF(s) Found")

            for pdf in pdf_files:
                st.write(f"📄 {pdf}")

        else:
            st.warning("No PDF files found.")

    else:
        st.error("Documents folder not found.")

    st.divider()

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    if st.button("📥 Export Chat"):

        data = json.dumps(
            st.session_state.messages,
            indent=4
        )

        st.download_button(
            "Download JSON",
            data,
            "chat.json",
            mime="application/json"
        )


# ---------------------------
# Header
# ---------------------------


st.title(
    "🤖 Local RAG AI Assistant"
)


st.caption(
"""
Ask questions from your documents.
Powered by ChromaDB + Ollama
"""
)



# ---------------------------
# Previous Messages
# ---------------------------

for msg in st.session_state.messages:


    with st.chat_message(
        msg["role"]
    ):

        st.markdown(
            msg["content"]
        )



# ---------------------------
# Chat Input
# ---------------------------


question=st.chat_input(
    "Ask your document..."
)



if question:


    st.session_state.messages.append(
        {
            "role":"user",
            "content":question
        }
    )


    with st.chat_message(
        "user"
    ):

        st.markdown(question)



    # Retrieve

    docs=retriever.invoke(
        question
    )



    context=""


    for doc in docs:

        context += (
            doc.page_content
            +
            "\n\n"
        )



    history=""


    for m in st.session_state.messages:

        history+=(
            m["role"]
            +
            ": "
            +
            m["content"]
            +
            "\n"
        )



    prompt=create_prompt(
        context,
        history,
        question
    )



    with st.chat_message(
        "assistant"
    ):


        placeholder=st.empty()


        response=""


        result=llm.invoke(
            prompt
        )


        answer=result.content



        # typing effect

        for word in answer.split():

            response += word+" "

            placeholder.markdown(
                response
            )

            time.sleep(
                0.03
            )



    st.session_state.messages.append(
        {
            "role":"assistant",
            "content":answer
        }
    )



    # Sources

    with st.expander(
        "📚 Sources"
    ):


        for i,doc in enumerate(
            docs,
            1
        ):

            st.write(
                f"""
Source {i}

{doc.metadata}

{doc.page_content[:300]}
"""
            )