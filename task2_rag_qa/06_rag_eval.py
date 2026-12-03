import re
from pathlib import Path

import chromadb
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "turkishmmlu_history.csv"
OUTPUT_PATH = BASE_DIR / "outputs" / "rag_results_plain.csv"
CHROMA_DIR = BASE_DIR / "vector_db" / "chroma_history"

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "turkish_history_chunks"

TOP_K = 3
MAX_CONTEXT_CHARS = 3000


def load_llm():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )

    model.eval()
    return tokenizer, model


def load_retriever():
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)
    return embedding_model, collection


def retrieve_context(row, embedding_model, collection, top_k=TOP_K):
    query = row["question"].strip()

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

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
            "distance": float(distance),
        })

    return retrieved


def build_context(retrieved_chunks):
    context_parts = []
    total_chars = 0

    for i, item in enumerate(retrieved_chunks, start=1):
        text = item["text"].strip()
        block = f"[{i}] {text}"

        if total_chars + len(block) > MAX_CONTEXT_CHARS:
            break

        context_parts.append(block)
        total_chars += len(block)

    return "\n\n".join(context_parts)


def build_rag_prompt(row, context):
    return f"""
    Aşağıda tarih ders kitaplarından alınmış bağlam bilgileri ve çoktan seçmeli bir tarih sorusu verilmiştir.

    Cevap verirken verilen bağlamdan yararlan.

    Bağlam:
    {context}

    Soru: 
    {row["question"]}

    Seçenekler:
    A) {row["A"]}
    B) {row["B"]}
    C) {row["C"]}
    D) {row["D"]}
    E) {row["E"]}

    Yalnızca doğru seçeneğin harfini yaz.
    Açıklama yapma.
    """.strip()


def generate_answer(tokenizer, model, prompt):
    messages = [
        {
            "role": "system",
            "content": (
                "Sen Türkçe tarih sorularını cevaplayan bir lise tarih öğretmenisin. "
                "Cevap olarak sadece A, B, C, D veya E harflerinden birini ver."
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=7000
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=8,
            min_new_tokens=1,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return response.strip()


def extract_answer_letter(output):
    if output is None:
        return None

    output = output.strip().upper()

    match = re.search(r"\b[A-E]\b", output)
    if match:
        return match.group(0)

    match = re.search(r"([A-E])[\)\.]", output)
    if match:
        return match.group(1)

    return None


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"Number of questions: {len(df)}")

    print("\nLoading embedding model and ChromaDB...")
    embedding_model, collection = load_retriever()
    print(f"Chroma collection count: {collection.count()}")

    print("\nLoading Qwen2.5-7B-Instruct model...")
    tokenizer, model = load_llm()

    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="RAG evaluation"):
        try:
            # Düz RAG: her soruda vector similarity ile top-k getir ve bağlamı enjekte et.
            retrieved_chunks = retrieve_context(
                row,
                embedding_model,
                collection,
                top_k=TOP_K,
            )

            context = build_context(retrieved_chunks)
            prompt = build_rag_prompt(row, context)

            raw_output = generate_answer(tokenizer, model, prompt)
            pred_letter = extract_answer_letter(raw_output)

            retrieved_pages = [
                f'{item["metadata"].get("file_name")}#p{item["metadata"].get("page")}'
                for item in retrieved_chunks
            ]

            retrieved_distances = [
                None if item["distance"] is None else round(float(item["distance"]), 4)
                for item in retrieved_chunks
            ]

            best_distance = retrieved_distances[0] if retrieved_distances else None

        except Exception as e:
            context = ""
            raw_output = f"ERROR: {e}"
            pred_letter = None
            retrieved_pages = []
            retrieved_distances = []
            best_distance = None

        gold_letter = str(row["answer_letter"]).strip().upper()
        is_correct = pred_letter == gold_letter

        results.append({
            "id": idx,
            "question": row["question"],
            "A": row["A"],
            "B": row["B"],
            "C": row["C"],
            "D": row["D"],
            "E": row["E"],
            "gold_answer": gold_letter,
            "rag_output": raw_output,
            "rag_pred": pred_letter,
            "is_correct": is_correct,
            "best_distance": best_distance,
            "retrieved_pages": " | ".join(retrieved_pages),
            "retrieved_distances": " | ".join(map(str, retrieved_distances)),
            "context_preview": context[:1500]
        })

        if len(results) % 10 == 0:
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    result_df = pd.DataFrame(results)

    correct = int(result_df["is_correct"].sum())
    total = len(result_df)
    accuracy = correct / total if total > 0 else 0.0

    print("\nPlain RAG evaluation completed.")
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Saved to: {OUTPUT_PATH}\n")


if __name__ == "__main__":
    main()
