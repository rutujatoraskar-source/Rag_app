
import os
from langchain_community.document_loaders import PyPDFLoader


def load_documents(documents_path="documents"):
    documents = []

    print("Documents path:", documents_path)
    print("Exists:", os.path.exists(documents_path))
    print("Files:", os.listdir(documents_path))

    for file in os.listdir(documents_path):
        if file.endswith(".pdf"):
            file_path = os.path.join(documents_path, file)
            print("Loading:", file_path)

            loader = PyPDFLoader(file_path)
            docs = loader.load()

            print("Pages loaded:", len(docs))

            if docs:
                print("First page characters:", len(docs[0].page_content))
                print(repr(docs[0].page_content[:200]))

            documents.extend(docs)

    return documents