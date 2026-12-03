import re
from pathlib import Path

import chromadb
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "turkishmmlu_history.csv"
OUTPUT_PATH = BASE_DIR / "outputs" / "rag_results_selective.csv"
CHROMA_DIR = BASE_DIR / "vector_db" / "chroma_history"

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "turkish_history_chunks"

TOP_K = 3
VECTOR_CANDIDATES = 40
MAX_CONTEXT_CHARS = 3000
MAX_DISTANCE = 0.42

# Kendi paragrafını/tablosunu içeren (reading-comprehension) sorular.
# Bu sorularda cevap zaten soru metnindedir; dış bağlam yalnızca gürültü ekler.
SELF_CONTAINED_HINTS = [
    "yukarıdaki",
    "yukarıda verilen",
    "yukarıda ki",
    "metne göre",
    "metinde",
    "metinden",
    "parçaya göre",
    "parçada",
    "tabloya göre",
    "grafiğe göre",
    "görsele göre",
    "haritaya göre",
    "verilen bilgilere göre",
    "yukarıdaki bilgilere göre",
]

ACTIVITY_HINTS = [
    "cevaplayınız",
    "açıklayınız",
    "belirtiniz",
    "söyleyiniz",
    "yorumlayınız",
    "değerlendiriniz",
    "karşılaştırınız",
    "görselden yararlanarak",
    "aşağıdaki alana",
    "öğretmeninizin rehberliğinde",
    "boş bırakılan",
]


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


def make_chunk_key(metadata):
    return (
        str(metadata.get("file_name", "")),
        int(metadata.get("page", -1)),
        int(metadata.get("local_chunk_id", -1)),
    )


def is_self_contained_question(row):
    lower_question = str(row["question"]).lower()

    if any(hint in lower_question for hint in SELF_CONTAINED_HINTS):
        return True

    if len(lower_question) >= 400:
        return True

    return False


def is_noisy_activity_chunk(text):
    lower_text = text.lower()
    hint_count = sum(1 for hint in ACTIVITY_HINTS if hint in lower_text)
    numbered_prompts = len(re.findall(r"(^|\n)\s*\d{1,2}\.", text))
    option_count = len(re.findall(r"\b[A-E]\)", text))
    question_marks = text.count("?")
    dotted_blanks = text.count(".....")

    if option_count >= 4:
        return True
    if numbered_prompts >= 2 and question_marks >= 2:
        return True
    if hint_count >= 2:
        return True
    if dotted_blanks >= 2:
        return True

    return False


def retrieve_context(row, embedding_model, collection, top_k=TOP_K,):
    retrieval_query = row["question"].strip()

    query_embedding = embedding_model.encode(
        [retrieval_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=max(VECTOR_CANDIDATES, top_k),
        include=["documents", "metadatas", "distances"]
    )

    candidates = {}

    for rank, (doc, metadata, distance) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ), start=1):
        key = make_chunk_key(metadata)
        candidates[key] = {
            "text": doc,
            "metadata": metadata,
            "distance": float(distance),
            "vector_rank": rank,
        }

    reranked = []
    for item in candidates.values():
        if is_noisy_activity_chunk(item["text"]):
            continue

        # Zayıf semantik eşleşmeleri ele: alakasız kitap parçalarının
        # bağlama girip modeli yanlış yönlendirmesini engeller.
        if item["distance"] > MAX_DISTANCE:
            continue

        vector_rank = item.get("vector_rank")
        item["rerank_score"] = round(1.0 / (60 + vector_rank), 6)
        reranked.append(item)

    reranked.sort(key=lambda item: item["rerank_score"], reverse=True)

    return reranked[:top_k]


def build_context(retrieved_chunks):
    context_parts = []

    total_chars = 0

    for i, item in enumerate(retrieved_chunks, start=1):
        meta = item["metadata"]
        text = item["text"].strip()

        source = meta.get("source", "")
        page = meta.get("page", "")
        file_name = meta.get("file_name", "")

        block = f"[{i}] {text}"

        if total_chars + len(block) > MAX_CONTEXT_CHARS:
            break

        context_parts.append(block)
        total_chars += len(block)

    return "\n\n".join(context_parts)


def build_rag_prompt(row, context):
    options_block = f"""
    Seçenekler:
    A) {row["A"]}
    B) {row["B"]}
    C) {row["C"]}
    D) {row["D"]}
    E) {row["E"]}"""

    # Bağlam yoksa (self-contained soru veya yeterince benzer chunk bulunamadı)
    # saf zero-shot prompt'a düşüyoruz; gürültülü/alakasız bağlam enjekte etmiyoruz.
    if not context.strip():
        return f"""
        Aşağıdaki çoktan seçmeli tarih sorusunu cevapla.

        Soru: 
        {row["question"]}

        {options_block}

        Yalnızca doğru seçeneğin harfini yaz.
        Açıklama yapma.
        """.strip()

    return f"""
    Aşağıda tarih ders kitaplarından alınmış yardımcı bağlam bilgileri ve çoktan seçmeli bir tarih sorusu verilmiştir.

    Önce soruyu ve seçenekleri dikkatlice oku. Bağlam yalnızca yardımcı bir kaynaktır.
    Soruyu kendi tarih bilgin ve mantığınla cevapla; bağlam soruyla doğrudan ilgiliyse ondan yararlan.
    Bağlam soruyla ilgisizse veya soru metniyle çelişiyorsa bağlamı tamamen yok say.

    Bağlam:
    {context}

    Soru: 
    {row["question"]}

    {options_block}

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

    print("Loading embedding model and ChromaDB...")
    embedding_model, collection = load_retriever()
    print(f"Chroma collection count: {collection.count()}")

    print("Loading Qwen2.5-7B-Instruct model...")
    tokenizer, model = load_llm()

    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="RAG evaluation"):
        try:
            self_contained = is_self_contained_question(row)


            retrieved_chunks = retrieve_context(
                row,
                embedding_model,
                collection,
                top_k=TOP_K,
            )

            # Bağlamın generation'da gerçekten KULLANILIP kullanılmayacağına karar ver:
            # - Kendi paragrafını içeren sorularda dış bağlam yalnızca gürültü ekler.
            # - Mesafe kapısını geçen chunk yoksa enjekte edilecek güvenilir bağlam yoktur.
            if self_contained:
                mode = "skipped_self_contained"
                used_chunks = []
            elif len(retrieved_chunks) == 0:
                mode = "no_relevant_context"
                used_chunks = []
            else:
                mode = "rag_context"
                used_chunks = retrieved_chunks

            context = build_context(used_chunks)
            used_context = bool(context.strip())
            prompt = build_rag_prompt(row, context)

            raw_output = generate_answer(tokenizer, model, prompt)
            pred_letter = extract_answer_letter(raw_output)

            # retrieved_* her zaman vector search'ün (kapıdan geçen) sonucunu gösterir;
            # bu sayede self-contained sorularda bile ne bulunduğu raporlanabilir.
            retrieved_pages = [
                f'{item["metadata"].get("file_name")}#p{item["metadata"].get("page")}'
                for item in retrieved_chunks
            ]

            retrieved_distances = [
                None if item["distance"] is None else round(float(item["distance"]), 4)
                for item in retrieved_chunks
            ]

            rerank_scores = [
                item.get("rerank_score")
                for item in retrieved_chunks
            ]

            best_distance = retrieved_distances[0] if retrieved_distances else None
            num_context_chunks = len(used_chunks)

        except Exception as e:
            context = ""
            raw_output = f"ERROR: {e}"
            pred_letter = None
            retrieved_pages = []
            retrieved_distances = []
            rerank_scores = []
            mode = "error"
            used_context = False
            best_distance = None
            num_context_chunks = 0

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
            # Şeffaflık alanları: sorunun gerçekten RAG bağlamı kullanıp kullanmadığını gösterir.
            "mode": mode,
            "used_context": used_context,
            "num_context_chunks": num_context_chunks,
            "best_distance": best_distance,
            "retrieved_pages": " | ".join(retrieved_pages),
            "retrieved_distances": " | ".join(map(str, retrieved_distances)),
            "rerank_scores": " | ".join(map(str, rerank_scores)),
            "context_preview": context[:1500]
        })

        # Her 10 sorudan sonra kaydediyorum ki işlem yarıda kesilirse sonuçlar kaybolmasın
        if len(results) % 10 == 0:
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    result_df = pd.DataFrame(results)

    correct = int(result_df["is_correct"].sum())
    total = len(result_df)
    accuracy = correct / total if total > 0 else 0.0

    used_mask = result_df["used_context"] == True
    used_count = int(used_mask.sum())
    not_used_count = total - used_count

    print("\nRAG evaluation completed.")
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nRetrieval Usage Document")
    print(f"Baglam (retrieval context) KULLANILAN sorular : {used_count}/{total}")
    print(f"Baglam KULLANILMAYAN (saf model bilgisi)      : {not_used_count}/{total}")

    print("\nMode Distribution:")
    for mode_name, count in result_df["mode"].value_counts().items():
        print(f"---{mode_name:24s}: {count}")

    print("\nAccuracy based on mode:")
    for mode_name, group in result_df.groupby("mode"):
        g_correct = int(group["is_correct"].sum())
        g_total = len(group)
        g_acc = g_correct / g_total if g_total > 0 else 0.0
        print(f"  {mode_name:24s}: {g_correct}/{g_total} ({g_acc:.4f})")

    if used_count > 0:
        used_acc = result_df.loc[used_mask, "is_correct"].mean()
        print(f"\nAccuracy in questions where context is used only.: {used_acc:.4f}")
    if not_used_count > 0:
        not_used_acc = result_df.loc[~used_mask, "is_correct"].mean()
        print(f"Accuracy in questions where context is not used    : {not_used_acc:.4f}")

    print(f"\nSaved to: {OUTPUT_PATH}\n")


if __name__ == "__main__":
    main()
