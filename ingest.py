import shutil
import time
from pathlib import Path

from langchain_chroma import Chroma

from utils.loader import load_documents
from utils.splitter import split_documents
from utils.embedding import get_embedding_model


BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_PATH = BASE_DIR / "documents"
CHROMA_DB_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "rag_documents"


def main():

    # ==================================================
    # LOAD DOCUMENTS
    # ==================================================

    print("=" * 50)
    print("Loading documents...")
    print("=" * 50)

    documents = load_documents(str(DOCUMENTS_PATH))

    print(f"\nDocuments Loaded: {len(documents)}")

    if not documents:
        print("❌ No documents found.")
        return

    # ==================================================
    # PREVIEW DOCUMENTS
    # ==================================================

    for i, doc in enumerate(documents[:3], start=1):

        print(f"\nDocument {i}")
        print("Page:", doc.metadata.get("page"))
        print("Length:", len(doc.page_content))
        print(doc.page_content[:300])

    print(f"\nLoaded {len(documents)} pages.")
    print(f"First page characters: {len(documents[0].page_content)}")

    # ==================================================
    # SPLIT DOCUMENTS
    # ==================================================

    print("\n" + "=" * 50)
    print("Splitting documents...")
    print("=" * 50)

    chunks = split_documents(documents)

    print(f"Chunks Created: {len(chunks)}")

    if not chunks:
        print("❌ No chunks created.")
        return

    # ==================================================
    # CHUNK STATISTICS
    # ==================================================

    chunk_lengths = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    print("\nChunk Statistics")
    print("-" * 50)

    print("Total Chunks:", len(chunks))
    print("Min Chunk Size:", min(chunk_lengths))
    print("Max Chunk Size:", max(chunk_lengths))

    print(
        "Average Chunk Size:",
        round(sum(chunk_lengths) / len(chunk_lengths), 2)
    )

    print("\nFirst 10 Chunk Lengths:")

    for i, length in enumerate(chunk_lengths[:10], start=1):
        print(f"Chunk {i}: {length}")

    if max(chunk_lengths) > 2000:

        print(
            "\n⚠️ WARNING: Some chunks are larger than 2000 characters."
        )

    if len(chunks) < len(documents) * 2:

        print(
            "\n⚠️ WARNING: Very few chunks were created."
        )

    # ==================================================
    # PREVIEW CHUNKS
    # ==================================================

    for i, chunk in enumerate(chunks[:5], start=1):

        print("\n" + "-" * 50)

        print(
            f"Chunk {i} "
            f"(Length={len(chunk.page_content)})"
        )

        print(chunk.page_content[:500])

    # ==================================================
    # LOAD EMBEDDING MODEL
    # ==================================================

    print("\n" + "=" * 50)
    print("Loading embedding model...")
    print("=" * 50)

    embedding_model = get_embedding_model()

    print("✅ Embedding model loaded.")

    # ==================================================
    # TEST EMBEDDING
    # ==================================================

    print("\nTesting embedding...")

    start = time.time()

    vector = embedding_model.embed_query(
        "आजच्या ठळक बातम्या"
    )

    print("Embedding Dimension:", len(vector))

    print(
        "Embedding Time:",
        round(time.time() - start, 2),
        "seconds"
    )

    # ==================================================
    # DELETE OLD CHROMA DB
    # ==================================================

    if CHROMA_DB_PATH.exists():

        print("\nDeleting old ChromaDB...")

        shutil.rmtree(
            CHROMA_DB_PATH,
            ignore_errors=True
        )

    # ==================================================
    # CREATE CHROMA DB
    # ==================================================

    print("\n" + "=" * 50)
    print("Creating ChromaDB...")
    print("=" * 50)

    print(f"Documents going into Chroma: {len(chunks)}")

    start = time.time()

    try:

        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=str(CHROMA_DB_PATH),
            collection_name=COLLECTION_NAME,
        )

        elapsed = time.time() - start

        print(
            f"\n✅ ChromaDB created in {elapsed:.2f} seconds"
        )

    except Exception as e:

        print("\n❌ ChromaDB creation failed")
        print(type(e).__name__)
        print(str(e))
        raise

    print(
        "Collection Count:",
        vector_db._collection.count()
    )

    # ==================================================
    # METADATA TEST
    # ==================================================

    print("\nMetadata Preview")

    sample = vector_db.get(limit=3)

    for i in range(len(sample["documents"])):

        print(f"\nStored Document {i + 1}")

        print(
            sample["documents"][i][:300]
        )

        print(
            "Metadata:",
            sample["metadatas"][i]
        )

    # ==================================================
    # RETRIEVAL QUALITY TEST
    # ==================================================

    print("\nTesting retrieval quality...")

    test_queries = [
        "देवेंद्र फडणवीस",
        "आजच्या ठळक बातम्या",
        "पावसाची स्थिती",
        "राज्य सरकार"
    ]

    for query in test_queries:

        print("\n" + "=" * 50)

        print("QUERY:", query)

        results = vector_db.similarity_search_with_score(
            query,
            k=5
        )

        for rank, (doc, score) in enumerate(
            results,
            start=1
        ):

            print("\n" + "-" * 40)

            print(f"Rank: {rank}")
            print(f"Score: {score}")

            print(
                "Source:",
                doc.metadata.get("source")
            )

            print(
                "Page:",
                doc.metadata.get("page")
            )

            print(
                doc.page_content[:500]
            )

    # ==================================================
    # FINAL SEARCH TEST
    # ==================================================

    print("\nTesting similarity search...")

    test_queries = [
        "आजच्या ठळक बातम्या",
        "पुणे",
        "राज्य सरकार",
        "पावसाची स्थिती"
    ]

    for query in test_queries:

        print("\n" + "-" * 50)

        print("Query:", query)

        results = vector_db.similarity_search(
            query,
            k=2
        )

        print("Retrieved:", len(results))

        for i, doc in enumerate(results, start=1):

            print(f"\nResult {i}")

            print(
                doc.page_content[:300]
            )

    print("\n🎉 ChromaDB created successfully!")


if __name__ == "__main__":
    main()