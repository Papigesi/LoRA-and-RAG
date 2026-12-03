# LLM-DSD Final Project — LoRA and RAG

Two LLM experiments built on `Qwen/Qwen2.5-7B-Instruct`, loaded in 4-bit:

- **Task 1 (`task1_lora/`)** — LoRA fine-tuning for English → Turkish translation, evaluated with COMET.
- **Task 2 (`task2_rag_qa/`)** — Retrieval-augmented generation over Turkish history textbooks for multiple-choice QA, comparing plain RAG and selective RAG against a zero-shot baseline.

The tasks are independent: Task 2 uses the base instruction model, not the translation adapter from Task 1.

## Setup

Run all commands below from the **project root**, which contains this README.

```bash
pip install -r requirements.txt
```

Training and LLM inference require a CUDA GPU. The scripts use BF16 computation and `bitsandbytes` 4-bit quantization; use a compatible GPU and a CUDA-enabled PyTorch installation. COMET evaluation can also run on CPU.

Model weights are downloaded from Hugging Face when needed, except that `task1_lora/03_generate_translations.py` loads the base model and tokenizer from the local cache (`local_files_only=True`). Running the training step populates that cache. To use an externally obtained adapter without training, cache `Qwen/Qwen2.5-7B-Instruct` first or change those loading options to allow downloading.

Dependencies are currently unpinned. Record package versions, model revisions, and dataset/book versions when reproducing an experiment.

## Repository contents and artifact policy

Keep source code, setup instructions, and small evaluation artifacts in GitHub. Download or regenerate large data and intermediate artifacts locally.

| Path | Recommended GitHub contents | How to obtain excluded artifacts |
| --- | --- | --- |
| `task1_lora/data/` | Exclude raw corpora and processed JSONL files. | Download the training corpus and supply the development/test files as described below; run preprocessing. |
| `task1_lora/results/comet/` | Keep aggregate COMET results and per-segment scores. | Run `04_evaluate_with_comet.py`. |
| `task1_lora/results/translations/` | Keep predictions and selected indices; include source/reference examples only where redistribution terms permit. | Run `03_generate_translations.py`. |
| `task1_lora/results/qwen_lora_wmt16_en_tr/final_adapter/` | Optional model artifact; preferably distribute through Hugging Face or a GitHub Release and link it here. | Run `02_train_lora.py`, or place a separately distributed adapter at this exact path. |
| `task1_lora/results/qwen_lora_wmt16_en_tr/checkpoint-*/` | Exclude intermediate checkpoints, optimizer state, and other training state. | Generated during training; primarily useful for resuming it. |
| `task2_rag_qa/data/` | Exclude textbook PDFs. The small question CSV is optional, subject to dataset redistribution terms. | Download the books manually and run `01_prepare_dataset.py` for the questions. |
| `task2_rag_qa/outputs/` | Keep evaluation/comparison CSVs. Exclude `history_chunks.jsonl`, `history_clean_blocks.jsonl`, and `history_skipped_blocks.jsonl`. | Run extraction and evaluation scripts. |
| `task2_rag_qa/vector_db/` | Exclude the generated Chroma database. | Run `02_extract_and_chunk_book.py`, then `03_build_vector_db.py`. |

The Chroma database stores textbook passages and metadata as well as embeddings. Treat it and the extracted JSONL files as derived textbook content when considering redistribution. Evaluation CSVs may also contain questions or context excerpts; check their contents before publishing.

These are publishing guidelines, not automatic exclusions: configure `.gitignore` before staging files. A `.gitignore` does not remove files already tracked by Git. Replace machine-specific absolute paths in shared result metadata with relative paths.

## Task 1 — LoRA translation

### Prepare the data

Download the SETIMES v2 English–Turkish training corpus from OPUS:

```bash
python task1_lora/00_download_wmt16_data.py
```

This script creates `train.eng` and `train.tur` only. Despite the local directory name `wmt16_en_tr`, it does **not** download the WMT development or test sets.

Obtain the English–Turkish development and test data separately from the [WMT16 translation task downloads](https://www.statmt.org/wmt16/translation-task.html). Prepare UTF-8 plain-text files with one sentence per line and matching English/Turkish line order. If the downloaded files use SGML, extract the segment text rather than simply renaming them. Place the files as follows:

```text
task1_lora/data/raw/wmt16_en_tr/
├── train.eng     # English training sentences; downloaded by step 00
├── train.tur     # Turkish training sentences; downloaded by step 00
├── dev.eng       # English development sentences; supplied separately
├── dev.tur       # Turkish development references; supplied separately
├── test.eng      # English test sentences; supplied separately
└── test.tur      # Turkish test references; supplied separately
```

Record the source split and any conversion steps used. Reproducing the saved test subset requires the same test files and sentence order; filenames alone do not identify a dataset version.

### Train and evaluate

After all six data files are available, run:

```bash
python task1_lora/01_prepare_dataset.py          # Build chat-format train/validation JSONL
python task1_lora/02_train_lora.py               # Train and save the final adapter
python task1_lora/03_generate_translations.py    # Translate 200 test examples
python task1_lora/04_evaluate_with_comet.py      # Score translations with COMET
```

The training configuration uses up to 25,000 training examples and 1,000 validation examples, one epoch, and LoRA with `r=16`, `alpha=32`, and dropout `0.05` on the attention projection layers.

The final adapter is saved under `task1_lora/results/qwen_lora_wmt16_en_tr/final_adapter/`. It contains adapter weights and configuration, not the full base model; inference also requires `Qwen/Qwen2.5-7B-Instruct`. No external adapter download is configured in the scripts. If weights are omitted from the repository, train them with step 02 or supply them separately at the expected location before step 03.

Translation generation selects 200 test examples using `random_state=42` and saves predictions, source/reference text, selected indices, and the selected subset under `task1_lora/results/translations/`.

COMET uses `Unbabel/wmt22-comet-da` and writes aggregate results to `task1_lora/results/comet/lora_comet_results.json` and per-segment scores to `lora_segment_scores.txt`.

## Task 2 — RAG history QA

### Prepare the questions and textbooks

The question preparation script downloads the `History` configuration, `test` split, from `AYueksel/TurkishMMLU` on Hugging Face and saves `task2_rag_qa/data/turkishmmlu_history.csv`.

Download the MEB high-school history textbook PDFs from [OGM Materyal](https://ogmmateryal.eba.gov.tr/) and place them under these exact filenames:

```text
task2_rag_qa/data/books/
├── tarih_9.pdf
├── tarih_10.pdf
├── tarih_11.pdf
└── inkilap_12.pdf
```

Create the data directory before running the question preparation script, which does not create its parent directory:

```bash
python -c "from pathlib import Path; Path('task2_rag_qa/data/books').mkdir(parents=True, exist_ok=True)"
python task2_rag_qa/01_prepare_dataset.py
```

Record the textbook editions used: changes to text or pagination affect chunks, retrieval, and results.

### Build the index and evaluate

With the PDFs in place, run from the project root:

```bash
python task2_rag_qa/02_extract_and_chunk_book.py   # Extract, clean, and chunk textbook text
python task2_rag_qa/03_build_vector_db.py          # Embed chunks into a persistent Chroma DB
python task2_rag_qa/04_test_chroma_retrieval.py    # Optional retrieval sanity check
python task2_rag_qa/05_zero_shot_eval.py           # Evaluate the zero-shot baseline
python task2_rag_qa/06_rag_eval.py                 # Evaluate plain RAG
python task2_rag_qa/07_selective_rag_eval.py       # Evaluate selective RAG
python task2_rag_qa/08_compare_results.py         # Compare both RAG runs with zero-shot
```

The index uses `BAAI/bge-m3` embeddings and the Chroma collection `turkish_history_chunks`, stored at `task2_rag_qa/vector_db/chroma_history/`. The index-building script has `RESET_DB=True` and rebuilds an existing database at that location.

Plain RAG retrieves up to three chunks. Selective RAG adds candidate reranking, distance filtering, and heuristics to decide whether to use retrieved context.

Evaluation writes the following files under `task2_rag_qa/outputs/`:

- `zero_shot_results.csv`
- `rag_results_plain.csv`
- `rag_results_selective.csv`
- `rag_plain_improved_cases.csv` and `rag_plain_worsened_cases.csv`
- `rag_selective_improved_cases.csv` and `rag_selective_worsened_cases.csv`

The comparison script prints accuracy and the number of improved/worsened cases. It uses a working-directory-relative path, so run it from the project root as shown above. The zero-shot baseline can run after question preparation without the PDFs or vector database; the RAG runs require the completed index.
