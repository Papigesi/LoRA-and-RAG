import json
import shutil
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent

CHUNKS_PATH =  BASE_DIR / "outputs" / "history_chunks.jsonl"
CHROMA_DIR = BASE_DIR / "vector_db" / "chroma_history"
COLLECTION_NAME = "turkish_history_chunks"

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

RESET_DB = True
BATCH_SIZE = 64


def load_chunks(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Chunk file not found: {path}")

    chunks = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            text = item["text"].strip()

            if len(text) < 100:
                continue

            chunks.append(item)

    return chunks


def create_safe_id(chunk):
    metadata = chunk["metadata"]
    file_name = metadata.get("file_name", "unknown_file")
    page = metadata.get("page", "unknown_page")
    chunk_id = chunk.get("chunk_id", "unknown_chunk")

    return f"{file_name}_page_{page}_chunk_{chunk_id}"


def flatten_metadata(chunk):

    metadata = chunk.get("metadata", {})

    return {
        "source": str(metadata.get("source", "")),
        "file_name": str(metadata.get("file_name", "")),
        "page": int(metadata.get("page", -1)),
        "local_chunk_id": int(metadata.get("local_chunk_id", -1)),
        "chunk_id": int(chunk.get("chunk_id", -1)),
    }


def batched(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def main():
    print("Loading chunks...")
    chunks = load_chunks(CHUNKS_PATH)
    print(f"Total chunks loaded: {len(chunks)}")

    if RESET_DB and CHROMA_DIR.exists():
        print(f"Removing existing Chroma DB: {CHROMA_DIR}")
        shutil.rmtree(CHROMA_DIR)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("Creating Chroma persistent client...")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "description": "MEB Turkish history textbook chunks for RAG"
        }
    )

    print("Adding chunks to ChromaDB...")

    for batch in tqdm(list(batched(chunks, BATCH_SIZE)), desc="Indexing batches"):
        documents = [item["text"] for item in batch]
        ids = [create_safe_id(item) for item in batch]
        metadatas = [flatten_metadata(item) for item in batch]

        embeddings = embedding_model.encode(
            documents,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        ).tolist()

        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )

    print("\nChromaDB index created successfully.")
    print(f"Persist directory: {CHROMA_DIR}")
    print(f"Collection name: {COLLECTION_NAME}")
    print(f"Total documents in collection: {collection.count()}")


if __name__ == "__main__":
    main()
