import re
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "turkishmmlu_history.csv"
OUTPUT_PATH = BASE_DIR / "outputs" / "zero_shot_results.csv"

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"


def load_llm():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        quantization_config=bnb_config, # To save memory
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )
    
    model.eval()
    return tokenizer, model


def build_zero_shot_prompt(row):
    return f"""
    Aşağıdaki çoktan seçmeli tarih sorusunu cevapla.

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
        return_tensors="pt"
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

    print("\nLoading Qwen2.5-7B-Instruct model...")
    tokenizer, model = load_llm()

    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Zero-shot evaluation"):
        prompt = build_zero_shot_prompt(row)

        try:
            raw_output = generate_answer(tokenizer, model, prompt)
            pred_letter = extract_answer_letter(raw_output)
        except Exception as e:
            raw_output = f"ERROR: {e}"
            pred_letter = None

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
            "zero_shot_output": raw_output,
            "zero_shot_pred": pred_letter,
            "is_correct": is_correct
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    correct = int(result_df["is_correct"].sum())
    total = len(result_df)
    accuracy = correct / total if total > 0 else 0.0

    print("\nZero-shot evaluation completed.")
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Saved to: {OUTPUT_PATH}\n")


if __name__ == "__main__":
    main()