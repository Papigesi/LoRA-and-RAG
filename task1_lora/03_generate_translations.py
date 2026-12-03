from pathlib import Path

from typing import List
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import pandas as pd
import re


MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw" / "wmt16_en_tr"
RESULTS_DIR = BASE_DIR / "results"

ADAPTER_DIR = RESULTS_DIR / "qwen_lora_wmt16_en_tr" / "final_adapter"
TRANSLATION_DIR = RESULTS_DIR / "translations"
SELECTED_INDICES_FILE = TRANSLATION_DIR / "selected_indices.txt"
SELECTED_SUBSET_FILE = TRANSLATION_DIR / "wmt16_en_tr_test_subset_200.csv"
TRANSLATION_DIR.mkdir(parents=True, exist_ok=True)

TEST_SRC_FILE = RAW_DIR / "test.eng"
TEST_REF_FILE = RAW_DIR / "test.tur"

SOURCE_OUT_FILE = TRANSLATION_DIR / "sources.txt"
REFERENCE_OUT_FILE = TRANSLATION_DIR / "references.txt"
LORA_OUTPUT_FILE = TRANSLATION_DIR / "lora_outputs.txt"

MAX_TEST_SAMPLES = 200
RANDOM_SEED = 42

SYSTEM_PROMPT = (
    "You are a professional translator. "
    "Translate English text into Turkish. "
    "Return only the translation."
)


def read_lines(path: Path):
    if not path.exists():
        FileNotFoundError("File not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]
    

def save_lines(lines: List, path: Path):
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            line = line.replace("\n", " ").strip()
            f.write(line + "\n")

        
def build_messages(source_sentence: str):
    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                "Translate the following English sentence into Turkish:\n"
                f"{source_sentence.strip()}"
            ),
        }
    ]


import re

def clean_translation(text: str) -> str:
    text = text.strip()

    text = re.sub(
        r"^(Turkish translation:|Turkish:|Translation:|Answer:)\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = " ".join(line.strip() for line in text.splitlines() if line.strip())

    return text.strip()


def translate_sentence(model, tokenizer, sentence: str) -> str:
    messages = build_messages(sentence)

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(model.device)

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_token_id = im_end_id if im_end_id is not None else tokenizer.eos_token_id

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            min_new_tokens=5,
            do_sample=False,
            num_beams=3,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_token_id,
        )

    # Sadece yeni üretilen tokenları decode ediyoruz.
    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]

    raw_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    generated_text = clean_translation(raw_text)

    return generated_text.strip()


def main():
    print("Reading WMT16 test files...")

    sources = read_lines(TEST_SRC_FILE)
    references = read_lines(TEST_REF_FILE)

    if len(sources) != len(references):
        raise ValueError(
            f"Source/reference length mismatch: "
            f"{len(sources)} vs {len(references)}"
        )

    df = pd.DataFrame({
    "id": list(range(len(sources))),
    "source": sources,
    "reference": references
    })

    if MAX_TEST_SAMPLES is not None:
        subset = (
            df.sample(n=MAX_TEST_SAMPLES, random_state=RANDOM_SEED)
            .sort_values("id")
            .reset_index(drop=True)
        )
    else:
        subset = df.copy()

    sources = subset["source"].tolist()
    references = subset["reference"].tolist()

    subset.to_csv(SELECTED_SUBSET_FILE, index=False, encoding="utf-8")

    with SELECTED_INDICES_FILE.open("w", encoding="utf-8") as f:
        for idx in subset["id"].tolist():
            f.write(str(idx) + "\n")

    print(f"Selected {len(subset)} test examples using pandas sample with random_state={RANDOM_SEED}.")
    print(f"Selected subset saved to: {SELECTED_SUBSET_FILE}")
    print(f"Selected indices saved to: {SELECTED_INDICES_FILE}")

    print(f"Number of test examples: {len(sources)}")

    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(f"LoRA adapter directory not found: {ADAPTER_DIR}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
        local_files_only=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    print("Loading base model in 4-bit BF16...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        local_files_only=True
    )

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_DIR)
    )

    model.eval()
    print("Generating translations...")
    translations = []

    for source in tqdm(sources):
        source_text = translate_sentence(model, tokenizer, source)
        translations.append(source_text)

    print("Saving files...")
    save_lines(sources, SOURCE_OUT_FILE)
    save_lines(references, REFERENCE_OUT_FILE)
    save_lines(translations, LORA_OUTPUT_FILE)

    print("Generation completed.")
    print(f"Sources: {SOURCE_OUT_FILE}")
    print(f"References: {REFERENCE_OUT_FILE}")
    print(f"LoRA outputs: {LORA_OUTPUT_FILE}")


if __name__ == "__main__":
    main()