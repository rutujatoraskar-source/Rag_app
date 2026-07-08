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
    # ---------------------------
    # Load Documents
    # ---------------------------
    print("=" * 50)
    print("Loading documents...")
    print("=" * 50)

    documents = load_documents(str(DOCUMENTS_PATH))

    print(f"Loaded {len(documents)} pages.")

    if not documents:
        print("❌ No documents found.")
        return

    print(f"First page characters: {len(documents[0].page_content)}")
    print(documents[0].page_content[:300])

    # ---------------------------
    # Split Documents
    # ---------------------------
    print("\n" + "=" * 50)
    print("Splitting documents...")
    print("=" * 50)

    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    if not chunks:
        print("❌ No chunks created.")
        return

    print(f"First chunk characters: {len(chunks[0].page_content)}")

    # ---------------------------
    # Load Embedding Model
    # ---------------------------
    print("\n" + "=" * 50)
    print("Loading embedding model...")
    print("=" * 50)

    embedding_model = get_embedding_model()

    print("✅ Embedding model loaded.")

    # ---------------------------
    # Test Embedding
    # ---------------------------
    print("\nTesting embedding...")

    start = time.time()

    vector = embedding_model.embed_query("Hello World")

    print("Embedding Dimension:", len(vector))
    print("Embedding Time:", round(time.time() - start, 2), "seconds")

    # ---------------------------
    # Delete old database
    # ---------------------------
    if CHROMA_DB_PATH.exists():
        print("\nDeleting old ChromaDB...")
        shutil.rmtree(CHROMA_DB_PATH)

    # ---------------------------
    # Create ChromaDB
    # ---------------------------
    print("\n" + "=" * 50)
    print("Creating ChromaDB...")
    print("=" * 50)

    start = time.time()

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=str(CHROMA_DB_PATH),
        collection_name=COLLECTION_NAME,
    )

    elapsed = time.time() - start

    print(f"✅ ChromaDB created in {elapsed:.2f} seconds")

    print("Collection Count:", vector_db._collection.count())

    # ---------------------------
    # Test Search
    # ---------------------------
    print("\nTesting similarity search...")

    results = vector_db.similarity_search("Android", k=2)

    print("Retrieved:", len(results))

    for i, doc in enumerate(results, start=1):
        print(f"\nResult {i}")
        print(doc.page_content[:300])

    print("\n🎉 Everything is working correctly!")


if __name__ == "__main__":
    main()