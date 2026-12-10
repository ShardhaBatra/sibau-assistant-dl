"""Merge LoRA adapter into the base model, then (optionally) convert to a 4-bit GGUF for laptop use.

  python -m training.merge_and_export --base Qwen/Qwen2.5-1.5B-Instruct --adapter models/adapter --out models/merged
Then (needs llama.cpp):
  git clone https://github.com/ggerganov/llama.cpp && pip install -r llama.cpp/requirements.txt
  python llama.cpp/convert_hf_to_gguf.py models/merged --outfile models/finetuned-f16.gguf
  llama.cpp/build/bin/llama-quantize models/finetuned-f16.gguf models/finetuned-q4_k_m.gguf Q4_K_M
Do the same for the un-tuned base model to get models/base-q4_k_m.gguf (needed for modes A and B).
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default="models/adapter")
    ap.add_argument("--out", default="models/merged")
    a = ap.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16)  # NOT 4-bit: merge in fp16
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print(f"Merged model saved to {a.out}")


if __name__ == "__main__":
    main()
