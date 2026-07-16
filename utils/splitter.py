from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=[
            "\n\n",
            "\n",
            "।",
            ". ",
            "? ",
            "! "
        ]
    )

    chunks = splitter.split_documents(
        documents
    )

    cleaned_chunks = []

    for chunk in chunks:

        text = chunk.page_content.strip()

        if len(text) < 200:
            continue

        cleaned_chunks.append(chunk)

    print("\n" + "=" * 50)
    print("SPLITTER REPORT")
    print("=" * 50)

    print("Documents:", len(documents))
    print("Chunks:", len(cleaned_chunks))

    if cleaned_chunks:

        sizes = [
            len(chunk.page_content)
            for chunk in cleaned_chunks
        ]

        print(
            "Min Chunk:",
            min(sizes)
        )

        print(
            "Max Chunk:",
            max(sizes)
        )

        print(
            "Average Chunk:",
            round(sum(sizes) / len(sizes))
        )

    return cleaned_chunks