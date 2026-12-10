"""LLM backends behind one interface: generate(messages) -> str."""
import os
import re
from pathlib import Path

from . import config
from .prompts import REFUSAL



class MockLLM:
    """Deterministic mock model for application and streaming tests."""

    def __init__(self, name="mock"):
        self.name = name

    def _response(self, messages):
        import re

        user_message = ""

        for message in reversed(messages):
            if message.get("role") == "user":
                user_message = message.get("content", "")
                break

        if (
            "attendance" in user_message.lower()
            and re.search(r"\b75\s*%", user_message)
        ):
            return (
                "According to the supplied university policy, "
                "students must maintain at least 75% attendance "
                "in each course to be eligible to sit in the "
                "final examination."
            )

        from .prompts import REFUSAL
        return REFUSAL

    def generate(self, messages, max_new_tokens=None, temperature=None):
        return self._response(messages)

    def stream(self, messages, max_new_tokens=None, temperature=None):
        """Yield deterministic response in small text chunks."""
        response = self._response(messages)

        # Simulate streaming without requiring a real LLM.
        words = response.split(" ")

        for index, word in enumerate(words):
            yield word if index == 0 else " " + word
class LlamaCppLLM:
    def __init__(self, gguf_path: str, name: str):
        path = Path(gguf_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"GGUF model not found: {path}. Set SIBAU_BASE_GGUF / "
                "SIBAU_FT_GGUF or place the model in the models/ directory."
            )
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ImportError(
                "llama-cpp-python is not installed. Install requirements-llama.txt "
                "or select SIBAU_LLM_BACKEND=mock for UI testing."
            ) from exc

        self.name = name
        self.llm = Llama(
            model_path=str(path),
            n_ctx=config.LLAMA_N_CTX,
            n_threads=config.LLAMA_N_THREADS,
            verbose=False,
        )

    def generate(self, messages, max_new_tokens=None, temperature=None) -> str:
        out = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_new_tokens or config.MAX_NEW_TOKENS,
            temperature=config.TEMPERATURE if temperature is None else temperature,
        )
        return out["choices"][0]["message"]["content"].strip()

    def stream(self, messages, **kw):
        for part in self.llm.create_chat_completion(
            messages=messages,
            max_tokens=config.MAX_NEW_TOKENS,
            temperature=config.TEMPERATURE,
            stream=True,
        ):
            token = part["choices"][0]["delta"].get("content")
            if token:
                yield token


class HFLLM:
    """Transformers model with optional LoRA adapter (GPU/Colab or supported local setup)."""
    def __init__(self, model_id: str, adapter: str | None, name: str, load_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.tok = AutoTokenizer.from_pretrained(model_id)
        kwargs = {"device_map": "auto"}

        if load_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

        if adapter:
            if not Path(adapter).is_dir():
                raise FileNotFoundError(f"LoRA adapter directory not found: {adapter}")
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)

        self.model.eval()

    def generate(self, messages, max_new_tokens=None, temperature=None) -> str:
        import torch

        prompt = self.tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        encoded = self.tok(prompt, return_tensors="pt")
        try:
            device = self.model.device
        except Exception:
            device = next(self.model.parameters()).device
        encoded = encoded.to(device)

        temp = config.TEMPERATURE if temperature is None else temperature
        generation_kwargs = {
            "max_new_tokens": max_new_tokens or config.MAX_NEW_TOKENS,
            "do_sample": temp > 0,
            "pad_token_id": self.tok.eos_token_id,
        }
        if temp > 0:
            generation_kwargs["temperature"] = temp

        with torch.no_grad():
            output = self.model.generate(**encoded, **generation_kwargs)

        prompt_length = encoded["input_ids"].shape[1]
        return self.tok.decode(
            output[0][prompt_length:],
            skip_special_tokens=True,
        ).strip()

    def stream(self, messages, **kw):
        # The backend supports a streaming API; HF currently yields one completed response.
        yield self.generate(messages)


_cache: dict = {}


def get_llm(kind: str):
    """kind: 'base' (modes A/B) or 'ft' (modes C/D). Models load once per process."""
    if kind in _cache:
        return _cache[kind]

    backend = config.LLM_BACKEND
    if backend == "mock":
        model = MockLLM(kind)
    elif backend == "llama_cpp":
        model_path = config.BASE_GGUF if kind == "base" else config.FT_GGUF
        model = LlamaCppLLM(model_path, kind)
    elif backend == "hf":
        model = HFLLM(
            config.BASE_HF_ID,
            None if kind == "base" else config.FT_ADAPTER,
            kind,
        )
    else:
        raise ValueError(f"Unknown SIBAU_LLM_BACKEND={backend}")

    _cache[kind] = model
    return model
