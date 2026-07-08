from pathlib import Path

from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent.parent

CHROMA_DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "rag_documents"


def load_vectorstore(embedding_model):
    return Chroma(
        persist_directory=str(CHROMA_DB_PATH),
        embedding_function=embedding_model,
        collection_name=COLLECTION_NAME,
    )