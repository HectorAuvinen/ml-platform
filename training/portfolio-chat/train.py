"""Supervised LoRA adaptation on reviewed, consented conversation examples."""

import argparse
import json
from pathlib import Path


def load_examples(path):
    examples = []
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            messages = json.loads(line)["messages"]
            if [m["role"] for m in messages] != ["system", "user", "assistant"]:
                raise ValueError("Expected reviewed system/user/assistant examples")
            if not all(
                isinstance(m["content"], str) and m["content"].strip() for m in messages
            ):
                raise ValueError("Empty or invalid message")
            examples.append(messages)
    if not examples:
        raise ValueError("Dataset contains no reviewed examples")
    return examples


def tokenize_example(messages, tokenizer, max_length):
    prefix = tokenizer.apply_chat_template(
        messages[:2], tokenize=True, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    )
    if full[: len(prefix)] != prefix:
        raise ValueError("Chat template prefix mismatch")
    if len(full) > max_length or len(full) <= len(prefix):
        return None
    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": [-100] * len(prefix) + full[len(prefix) :],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1)
    args = parser.parse_args()
    examples = load_examples(args.data)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Run training on a CUDA-capable GPU node")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    records = [
        r
        for messages in examples
        if (r := tokenize_example(messages, tokenizer, args.max_length))
    ]
    if not records:
        raise ValueError("No examples fit the configured token limit")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=quantization, device_map={"": 0}
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    model.config.use_cache = False
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            gradient_checkpointing=True,
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
            report_to="none",
            save_strategy="epoch",
        ),
        train_dataset=Dataset.from_list(records),
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
    )
    trainer.train()
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
