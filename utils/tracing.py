from langsmith import traceable
from utils.prompt import create_prompt


@traceable(name="Retrieve Documents")
def retrieve_documents(retriever, query):
    return retriever.invoke(query)


@traceable(name="Build Context")
def build_context(docs):

    context_parts = []

    for doc in docs:

        context_parts.append(
            f"""
[Source: {doc.metadata.get('source')}
Page: {doc.metadata.get('page')}]

{doc.page_content}
"""
        )

    return "\n\n".join(context_parts)


@traceable(name="Build History")
def build_history(messages):

    history = ""

    for m in messages:

        history += (
            m["role"]
            + ": "
            + m["content"]
            + "\n"
        )

    return history


@traceable(name="Create Prompt")
def create_traced_prompt(
    context,
    history,
    question
):
    return create_prompt(
        context,
        history,
        question
    )


@traceable(name="Generate Answer")
def generate_answer(
    llm,
    prompt
):
    return llm.invoke(prompt)