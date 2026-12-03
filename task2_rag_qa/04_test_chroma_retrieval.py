from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent

CHROMA_DIR = BASE_DIR / "vector_db" / "chroma_history"
COLLECTION_NAME = "turkish_history_chunks"

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"


def retrieve_context(question, top_k=5):
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    for doc, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "text": doc,
            "metadata": metadata,
            "distance": distance
        })

    return retrieved


def main():
    question = "Mondros Ateşkes Antlaşması'nın Osmanlı Devleti üzerindeki etkileri nelerdir?"

    retrieved_chunks = retrieve_context(question, top_k=5)

    print(f"Question: {question}")
    print("=" * 100)

    for i, item in enumerate(retrieved_chunks, start=1):
        print(f"\nResult {i}")
        print("-" * 100)
        print("Distance:", item["distance"])
        print("Metadata:", item["metadata"])
        print("Text:")
        print(item["text"][:1200])


if __name__ == "__main__":
    main()
