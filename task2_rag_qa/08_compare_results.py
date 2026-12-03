import pandas as pd

BASE = "task2_rag_qa/outputs"

zero = pd.read_csv(f"{BASE}/zero_shot_results.csv")

# (etiket, RAG sonuç dosyası) -> her biri zero-shot ile kıyaslanır.
RAG_RUNS = [
    ("plain", f"{BASE}/rag_results_plain.csv"),
    ("selective", f"{BASE}/rag_results_selective.csv"),
]


def compare(label, rag_path):
    try:
        rag = pd.read_csv(rag_path)
    except FileNotFoundError:
        print(f"[{label}] atlandı: {rag_path} bulunamadı (önce ilgili scripti çalıştır).")
        return

    rag_cols = ["id", "rag_pred", "is_correct", "retrieved_pages",
                "retrieved_distances", "context_preview"]
    # Seçici RAG dosyasında ek şeffaflık kolonları varsa onları da taşı.
    for extra in ["mode", "used_context", "num_context_chunks", "best_distance"]:
        if extra in rag.columns:
            rag_cols.append(extra)

    merged = zero[["id", "question", "gold_answer", "zero_shot_pred", "is_correct"]].merge(
        rag[rag_cols],
        on="id",
        suffixes=("_zero", "_rag")
    )

    improved = merged[(merged["is_correct_zero"] == False) & (merged["is_correct_rag"] == True)]
    worsened = merged[(merged["is_correct_zero"] == True) & (merged["is_correct_rag"] == False)]

    zs_acc = zero["is_correct"].mean()
    rag_acc = rag["is_correct"].mean()

    print(f"\n=== {label.upper()} RAG vs Zero-shot ===")
    print(f"Zero-shot accuracy : {zs_acc:.4f}")
    print(f"{label} RAG accuracy: {rag_acc:.4f}")
    print(f"Improved by RAG    : {len(improved)}")
    print(f"Worsened by RAG    : {len(worsened)}")

    improved.to_csv(f"{BASE}/rag_{label}_improved_cases.csv", index=False, encoding="utf-8-sig")
    worsened.to_csv(f"{BASE}/rag_{label}_worsened_cases.csv", index=False, encoding="utf-8-sig")


for label, path in RAG_RUNS:
    compare(label, path)
