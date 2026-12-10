"""Ordinary LoRA recipe transcribed from the executed project notebook.

GPU/Colab only. This script is not run during app tests or release checks.
The historical training base revision was not recorded; identical weights or
checkpoint step numbers are not promised on a new environment.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def read_examples(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        messages = row.get("messages", [])
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError(f"Expected chat messages ending in an assistant completion: {path}")
    return [{"prompt": r["messages"][:-1], "completion": r["messages"][-1:]} for r in rows]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/qa/sft/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/qa/sft/val.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-data", action="store_true", help="Validate chat records without loading a model")
    args = parser.parse_args()
    train, validation = read_examples(args.train), read_examples(args.val)
    if not train or not validation:
        raise ValueError("Both train and validation datasets are required")
    if args.check_data:
        print(json.dumps({"train_examples": len(train), "validation_examples": len(validation), "model_loaded": False}))
        return
    if args.out is None:
        parser.error("--out must name a new directory")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Choose an empty output directory; existing checkpoints are preserved")
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer
    if not torch.cuda.is_available():
        raise RuntimeError("Run on a Colab GPU")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    for row in train + validation:
        text = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=False)
        if len(tokenizer(text, add_special_tokens=False).input_ids) > 2304:
            raise ValueError("Inspect oversized examples rather than silently truncating them")
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                dtype=torch.float32, device_map={"": 0})
    model.config.use_cache = False
    adapter = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    config = SFTConfig(output_dir=str(args.out), num_train_epochs=3, learning_rate=1e-4,
                       per_device_train_batch_size=1, per_device_eval_batch_size=1,
                       gradient_accumulation_steps=8, lr_scheduler_type="cosine", warmup_steps=10,
                       fp16=True, bf16=False, gradient_checkpointing=True,
                       gradient_checkpointing_kwargs={"use_reentrant": False}, max_length=2304,
                       completion_only_loss=True, packing=False, eval_strategy="epoch", save_strategy="epoch",
                       load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
                       save_total_limit=2, seed=42, data_seed=42, logging_steps=5, report_to="none")
    trainer = SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(train),
                         eval_dataset=Dataset.from_list(validation), processing_class=tokenizer, peft_config=adapter)
    trainer.train()
    trainer.save_model(str(args.out / "best_adapter"))
    tokenizer.save_pretrained(args.out / "best_adapter")
    record = {"base_model": args.model, "requested_revision": args.revision,
              "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
              "validation_sha256": hashlib.sha256(args.val.read_bytes()).hexdigest(),
              "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "trl", "peft")},
              "best_checkpoint": trainer.state.best_model_checkpoint,
              "best_metric": trainer.state.best_metric, "log_history": trainer.state.log_history,
              "method": "LoRA, FP32 base with FP16 AMP; not QLoRA"}
    (args.out / "training_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
