import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, TaskType, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer, SFTConfig
from pathlib import Path

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "qwen_lora_wmt16_en_tr"

TRAIN_FILE = PROCESSED_DIR / "train.jsonl"
VALID_FILE = PROCESSED_DIR / "valid.jsonl"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

MAX_TRAIN_SAMPLES = 25000   
MAX_VALID_SAMPLES = 1000    


def main():
    dataset = load_dataset(
        "json",
        data_files={
            "train": str(TRAIN_FILE),
            "validation": str(VALID_FILE)
        }
    )

    if MAX_TRAIN_SAMPLES is not None:
        train_size = min(MAX_TRAIN_SAMPLES, len(dataset["train"]))
        dataset["train"] = dataset["train"].shuffle(seed=SEED).select(range(train_size))

    if MAX_VALID_SAMPLES is not None:
        valid_size = min(MAX_VALID_SAMPLES, len(dataset["validation"]))
        dataset["validation"] = dataset["validation"].select(range(valid_size))

    print(f"Training samples used: {len(dataset['train'])}")
    print(f"Validation samples used: {len(dataset['validation'])}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16, # To save memory
        device_map="auto",
        low_cpu_mem_usage=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", 
            "k_proj", 
            "v_proj", 
            "o_proj"
        ],
        bias="none",
        inference_mode=False
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        max_length=256,

        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,

        num_train_epochs=1,
        learning_rate=1e-4, # LoRa typically uses higher LR than full FT
        warmup_steps=20,

        logging_steps=20,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,

        fp16=False,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",

        packing=False,
        assistant_only_loss=True,

        eos_token="<|im_end|>",
        
        report_to="none"
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer
    )

    trainer.train()

    trainer.save_model(str(OUTPUT_DIR / "final_adapter"))
    tokenizer.save_pretrained(str(OUTPUT_DIR / "final_adapter"))

    print("Training completed successfully.")
    print(f"Adapter saved to: {str(OUTPUT_DIR)}/final_adapter")


if __name__ == "__main__":
    main()