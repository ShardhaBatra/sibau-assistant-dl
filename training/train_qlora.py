"""QLoRA fine-tuning. Run on a GPU (Colab T4 is enough for a 1.5B-3B model).

  pip install -r requirements-train.txt
  python -m training.train_qlora --model Qwen/Qwen2.5-1.5B-Instruct --out models/adapter
"""
import argparse
import inspect
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train", default="data/qa/sft/train.jsonl")
    ap.add_argument("--val", default="data/qa/sft/val.jsonl")
    ap.add_argument("--out", default="models/adapter")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--r", type=int, default=16)
    a = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer

    assert torch.cuda.is_available(), "No GPU found. Use Colab (Runtime > Change runtime type > T4 GPU)."
    bf16 = torch.cuda.is_bf16_supported()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    files = {"train": a.train}
    has_val = bool(a.val) and sum(1 for _ in open(a.val)) > 0
    if has_val:
        files["validation"] = a.val
    ds = load_dataset("json", data_files=files)

    def fmt(ex):  # render chat messages with the model's own template
        return {"text": tok.apply_chat_template(ex["messages"], tokenize=False)}
    ds = ds.map(fmt, remove_columns=ds["train"].column_names)

    cfg_kwargs = dict(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=5,
        save_strategy="epoch", save_total_limit=2, bf16=bf16, fp16=not bf16,
        gradient_checkpointing=True, report_to="none", dataset_text_field="text", packing=False,
    )
    sig = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs["max_length" if "max_length" in sig else "max_seq_length"] = a.max_len
    if has_val:
        cfg_kwargs["eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"] = "epoch"
        cfg_kwargs.update(load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False)
    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in sig}

    tr_kwargs = dict(model=model, args=SFTConfig(**cfg_kwargs), train_dataset=ds["train"], peft_config=lora)
    tr_sig = inspect.signature(SFTTrainer.__init__).parameters
    tr_kwargs["processing_class" if "processing_class" in tr_sig else "tokenizer"] = tok
    if has_val:
        tr_kwargs["eval_dataset"] = ds["validation"]
        tr_kwargs["callbacks"] = [EarlyStoppingCallback(early_stopping_patience=1)]
    trainer = SFTTrainer(**tr_kwargs)
    trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    json.dump(trainer.state.log_history, open(f"{a.out}/log_history.json", "w"), indent=1)
    print(f"Adapter saved to {a.out}")


if __name__ == "__main__":
    main()
