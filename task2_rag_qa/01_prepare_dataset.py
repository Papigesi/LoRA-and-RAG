from datasets import load_dataset
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "turkishmmlu_history.csv"

DATASET_NAME = "AYueksel/TurkishMMLU"

ds = load_dataset(DATASET_NAME, "History", split="test")

rows = []
for item in ds:
    question = item["question"]
    choices = item["choices"]
    answer_idx = item["answer"]
    metadata = item.get("metadata", {})

    rows.append({
        "question": question,
        "A": choices[0],
        "B": choices[1],
        "C": choices[2],
        "D": choices[3],
        "E": choices[4],
        "answer_idx": answer_idx,
        "answer_letter": item["answer"],
        "metadata": metadata
    })

df = pd.DataFrame(rows)
df.to_csv(DATA_DIR, index=False)

print(df.head())
print("Number of history questions:", len(df))
