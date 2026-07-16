import streamlit as st
import os
import json
import time
from dotenv import load_dotenv
from utils.tracing import create_traced_prompt
from utils.tracing import generate_answer

load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Marathi-RAG"

from utils.embedding import get_embedding_model
from utils.vectorstore import load_vectorstore
from utils.llm import get_llm
from utils.prompt import create_prompt

from utils.tracing import (
    retrieve_documents,
    build_context,
    build_history,
    create_traced_prompt,
    generate_answer
)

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
    st.session_state.messages = []

if "sources" not in st.session_state:
    st.session_state.sources = []


# ---------------------------
# Load RAG Components
# ---------------------------

@st.cache_resource
def load_system():

    embedding = get_embedding_model()

    db = load_vectorstore(
        embedding
    )

    retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10
        }
    )

    llm = get_llm()

    return retriever, llm, db


retriever, llm, db = load_system()


# ---------------------------
# Sidebar
# ---------------------------

with st.sidebar:

    st.title("📚 RAG Control Panel")

    st.divider()

    st.subheader("Database")

    st.metric(
        "Chunks",
        db._collection.count()
    )

    st.metric(
        "Embedding",
        "bge-m3:latest"
    )

    st.metric(
        "LLM",
        "Ollama"
    )


    st.divider()

    st.subheader("Loaded Documents")


    DOCUMENTS_PATH = r"D:\RAG_g\RAG_g\documents"


    if os.path.exists(DOCUMENTS_PATH):

        files = [
            file
            for file in os.listdir(DOCUMENTS_PATH)
            if file.lower().endswith(".json")
            or file.lower().endswith(".pdf")
        ]


        if files:

            st.success(
                f"{len(files)} Document(s) Found"
            )

            for file in files:
                st.write(
                    f"📄 {file}"
                )

        else:

            st.warning(
                "No documents found."
            )

    else:

        st.error(
            "Documents folder not found."
        )


    st.divider()


    if st.button("🗑 Clear Chat"):

        st.session_state.messages = []

        st.rerun()



# ---------------------------
# Header
# ---------------------------

st.title(
    "🤖 Local Marathi RAG Assistant"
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

    with st.chat_message(msg["role"]):

        st.markdown(
            msg["content"]
        )


# ---------------------------
# Chat Input
# ---------------------------

question = st.chat_input(
    "तुमचा प्रश्न विचारा..."
)



if question:


    st.session_state.messages.append(
        {
            "role":"user",
            "content":question
        }
    )


    with st.chat_message("user"):

        st.markdown(question)



    # ---------------------------
    # Query Processing
    # ---------------------------


    query = question.strip()


    if not query.startswith("query:"):

        query = "query: " + query



    # ---------------------------
    # Retrieval
    # ---------------------------


    headline_queries = [

        "आजच्या ठळक बातम्या",
        "मुख्य बातम्या",
        "आजच्या बातम्या",
        "वृत्तपत्राचा सारांश"

    ]


    is_headline_query = any(

        q in question

        for q in headline_queries

    )



    if is_headline_query:


        docs = db.similarity_search(

            "आजच्या मुख्य बातम्या",

            k=5

        )


    else:


       docs = retrieve_documents(
            retriever,
            query
        )




    print("\nQUESTION:")
    print(question)



    print("\nRETRIEVED DOCUMENTS:")


    for i,doc in enumerate(docs,1):

        print(

            i,

            doc.metadata.get("page")

        )



    # ---------------------------
    # Build Context
    # ---------------------------


    context = build_context(docs)


  


    # ---------------------------
    # History
    # ---------------------------


    history = build_history(
    st.session_state.messages
)



    # ---------------------------
    # Prompt
    # ---------------------------


    prompt = create_traced_prompt(
            context,
            history,
            question
        )
    # ---------------------------
    # Generate Answer
    # ---------------------------


    with st.chat_message("assistant"):


        placeholder = st.empty()


        result = generate_answer(
            llm,
            prompt
        )


        answer = result.content


        response = ""


        for word in answer.split():

            response += word + " "

            placeholder.markdown(response)

            time.sleep(0.02)



    # ---------------------------
    # Save Answer
    # ---------------------------


    st.session_state.messages.append(

        {
            "role":"assistant",
            "content":answer
        }

    )



    # ---------------------------
    # Sources
    # ---------------------------


    with st.expander("📚 Sources"):


        for i,doc in enumerate(docs,1):


            st.markdown(

                f"""
### Source {i}

**File:** {doc.metadata.get('source')}

**Page:** {doc.metadata.get('page')}


**Preview:**

{doc.page_content[:500]}...

"""

            )