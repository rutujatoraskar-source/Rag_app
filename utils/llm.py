from langchain_ollama import ChatOllama


def get_llm():

    return ChatOllama(

        model="qwen2.5:3b-instruct",

        temperature=0.2,

        streaming=True,

        num_ctx=4096

    )