from utils.embedding import get_embedding_model
from utils.vectorstore import load_vectorstore

embedding = get_embedding_model()

db = load_vectorstore(embedding)

query = input("Question: ")

results = db.similarity_search_with_score(
    query,
    k=10
)

print("\n" + "=" * 80)
print("RETRIEVAL RESULTS")
print("=" * 80)

for rank, (doc, score) in enumerate(results, start=1):

    print("\n" + "-" * 80)

    print("Rank:", rank)
    print("Score:", score)

    print(
        "Source:",
        doc.metadata.get("source")
    )

    print(
        "Page:",
        doc.metadata.get("page")
    )

    print("\nCONTENT:\n")

    print(doc.page_content[:1000])