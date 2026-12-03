import json
from pathlib import Path

import torch
from comet import download_model, load_from_checkpoint


BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
TRANSLATION_DIR = RESULTS_DIR / "translations"
COMET_DIR = RESULTS_DIR / "comet"
COMET_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_FILE = TRANSLATION_DIR / "sources.txt"
MT_FILE = TRANSLATION_DIR / "lora_outputs.txt"
REFERENCE_FILE = TRANSLATION_DIR / "references.txt"

OUTPUT_JSON = COMET_DIR / "lora_comet_results.json"
SEGMENT_SCORES_FILE = COMET_DIR / "lora_segment_scores.txt"

COMET_MODEL_NAME = "Unbabel/wmt22-comet-da"

BATCH_SIZE = 8


def read_lines(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    
    with path.open("r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]
    

def main():
    print("Reading translation files...")

    sources = read_lines(SOURCE_FILE)
    translations = read_lines(MT_FILE)
    references = read_lines(REFERENCE_FILE)

    if not (len(sources) == len(translations) == len(references)):
        raise ValueError(
            "File lengths don't match:\n"
            f"Sources: {len(sources)}\n"
            f"Translations: {len(translations)}\n"
            f"References: {len(references)}"
        )
    
    print(f"Number of examples: {len(sources)}")

    data = [
        {
            "src": src,
            "mt": mt,
            "ref": ref
        }
        for src, mt, ref in zip(sources, translations, references)
    ]

    print(f"Loading COMET model: {COMET_MODEL_NAME}")
    model_path = download_model(COMET_MODEL_NAME)
    comet_model = load_from_checkpoint(model_path)

    gpus = 1 if torch.cuda.is_available() else 0
    print(f"Running COMET evaluation on {'GPU' if gpus == 1 else 'CPU'}...")

    result = comet_model.predict(
        data,
        batch_size=BATCH_SIZE,
        gpus=gpus
    )

    if hasattr(result, "scores"):
        segment_scores = result.scores
    else:
        segment_scores = result["scores"]

    if hasattr(result, "system_score"):
        system_score = result.system_score
    elif isinstance(result, dict) and "system_score" in result:
        system_score = result["system_score"]
    else:
        system_score = sum(segment_scores) / len(segment_scores)

    print("\nCOMET Evaluation Completed")
    print(f"System COMET score: {system_score:.6f}")

    with SEGMENT_SCORES_FILE.open("w", encoding="utf-8") as f:
        for score in segment_scores:
            f.write(f"{score}\n")

    output = {
        "comet_model": COMET_MODEL_NAME,
        "num_examples": len(data),
        "system_score": float(system_score),
        "batch_size": BATCH_SIZE,
        "device": "cuda" if gpus == 1 else "cpu",
        "source_file": str(SOURCE_FILE),
        "mt_file": str(MT_FILE),
        "reference_file": str(REFERENCE_FILE)
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Segment scores saved to: {SEGMENT_SCORES_FILE}")
    print(f"Summary saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
