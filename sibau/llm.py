"""LLM backends behind one interface: generate(messages) -> str."""
import re
from . import config
from .prompts import REFUSAL


class MockLLM:
    """Deterministic fake used for tests/UI work. With context it quotes the first sentence of the
    top chunk; without context it answers 'I'm not sure' (like an un-grounded small model)."""
    def __init__(self, name="mock"):
        self.name = name

    def generate(self, messages, max_new_tokens=None, temperature=None) -> str:
        user = messages[-1]["content"]
        m = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\n\[2\]|\n\nQuestion:)", user, re.S)
        if "Context:" in user and m:
            first = " ".join(re.split(r"(?<=[.!?])\s+", m.group(1).strip())[:4])
            return f"{first} [1]"
        return "I'm not sure about this. " + REFUSAL

    def stream(self, messages, **kw):
        for tok in self.generate(messages).split(" "):
            yield tok + " "


class LlamaCppLLM:
    def __init__(self, gguf_path: str, name: str):
        from llama_cpp import Llama
        self.name = name
        self.llm = Llama(model_path=gguf_path, n_ctx=3072, n_threads=None, verbose=False)

    def generate(self, messages, max_new_tokens=None, temperature=None) -> str:
        out = self.llm.create_chat_completion(
            messages=messages, max_tokens=max_new_tokens or config.MAX_NEW_TOKENS,
            temperature=config.TEMPERATURE if temperature is None else temperature)
        return out["choices"][0]["message"]["content"].strip()

    def stream(self, messages, **kw):
        for part in self.llm.create_chat_completion(
                messages=messages, max_tokens=config.MAX_NEW_TOKENS,
                temperature=config.TEMPERATURE, stream=True):
            tok = part["choices"][0]["delta"].get("content")
            if tok:
                yield tok


class HFLLM:
    """transformers model, optionally with a LoRA adapter (for Colab/GPU evaluation)."""
    def __init__(self, model_id: str, adapter: str | None, name: str, load_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(model_id)
        kw = {"device_map": "auto"}
        if load_4bit and torch.cuda.is_available():
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def generate(self, messages, max_new_tokens=None, temperature=None) -> str:
        import torch
        text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ids = self.tok(text, return_tensors="pt").input_ids.to(self.model.device)
        temp = config.TEMPERATURE if temperature is None else temperature
        with torch.no_grad():
            out = self.model.generate(
                ids, max_new_tokens=max_new_tokens or config.MAX_NEW_TOKENS,
                do_sample=temp > 0, temperature=temp if temp > 0 else None,
                pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    def stream(self, messages, **kw):
        yield self.generate(messages)


_cache: dict = {}


def get_llm(kind: str):
    """kind: 'base' (modes A,B) or 'ft' (modes C,D). Models are loaded once and cached."""
    if kind in _cache:
        return _cache[kind]
    b = config.LLM_BACKEND
    if b == "mock":
        m = MockLLM(kind)
    elif b == "llama_cpp":
        m = LlamaCppLLM(config.BASE_GGUF if kind == "base" else config.FT_GGUF, kind)
    elif b == "hf":
        m = HFLLM(config.BASE_HF_ID, None if kind == "base" else config.FT_ADAPTER, kind)
    else:
        raise ValueError(f"Unknown SIBAU_LLM_BACKEND={b}")
    _cache[kind] = m
    return m
