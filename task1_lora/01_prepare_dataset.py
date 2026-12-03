import json
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "wmt16_en_tr"
PROCESSED_DIR = DATA_DIR / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_LANG = "eng"
TARGET_LANG = "tur"

TRAIN_SRC = RAW_DIR / f"train.{SOURCE_LANG}"
TRAIN_TGT = RAW_DIR / f"train.{TARGET_LANG}"

DEV_SRC = RAW_DIR / f"dev.{SOURCE_LANG}"
DEV_TGT = RAW_DIR / f"dev.{TARGET_LANG}"

TRAIN_OUT = PROCESSED_DIR / "train.jsonl"
VALID_OUT = PROCESSED_DIR / "valid.jsonl"

MAX_SOURCE_CHARS = 1000
MAX_TARGET_CHARS = 1000

SEED = 42


def read_parallel(src_path: Path, tgt_path: Path):
    if not src_path.exists() or not tgt_path.exists():
        raise FileNotFoundError(
            f"Missing files:\n{src_path}\n{tgt_path}\n"
            "Check your raw WMT16 data directory and file extensions."
        )

    pairs = []
    seen_pair = set()

    with src_path.open("r", encoding="utf-8") as src_file, tgt_path.open("r", encoding="utf-8") as tgt_file:
        for src, tgt in zip(src_file, tgt_file):
            src = src.strip()
            tgt = tgt.strip()

            if not src or not tgt:
                continue

            if len(src) > MAX_SOURCE_CHARS or len(tgt) > MAX_TARGET_CHARS:
                continue

            pair = (src, tgt)
            if pair in seen_pair:
                continue

            seen_pair.add(pair)
            pairs.append((src, tgt))

    return pairs


def convert_to_chat_format(pairs):
    examples = []

    for src, tgt in pairs:
        examples.append({
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a professional translator. "
                        "Translate English text into Turkish. "
                        "Return only the translation."
                    )
                },
                {
                    "role": "user",
                    "content": f"Translate the following English sentence into Turkish:\n{src}"
                },
                {
                    "role": "assistant",
                    "content": tgt
                }
            ]
        })

    return examples


def save_jsonl(examples, output_path: Path):
    with output_path.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")


def main():
    random.seed(SEED)

    train_pairs = read_parallel(TRAIN_SRC, TRAIN_TGT)
    valid_pairs = read_parallel(DEV_SRC, DEV_TGT)

    random.shuffle(train_pairs)
    random.shuffle(valid_pairs)

    train_examples = convert_to_chat_format(train_pairs)
    valid_examples = convert_to_chat_format(valid_pairs)

    save_jsonl(train_examples, TRAIN_OUT)
    save_jsonl(valid_examples, VALID_OUT)

    print(f"Saved {len(train_examples)} training examples.")
    print(f"Saved {len(valid_examples)} validation examples.")
    print(f"Output directory: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()