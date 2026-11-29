"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path(os.getenv("SIBAU_RAW_DIR", ROOT / "data" / "raw"))
QA_DIR = Path(os.getenv("SIBAU_QA_DIR", ROOT / "data" / "qa"))
INDEX_DIR = Path(os.getenv("SIBAU_INDEX_DIR", ROOT / "index"))
DB_PATH = Path(os.getenv("SIBAU_DB_PATH", ROOT / "sibau.db"))

# ---- Retrieval ----------------------------------------------------------
# "st"    = sentence-transformers (real system, multilingual)
# "tfidf" = scikit-learn fallback (only for tests / tiny corpora, no downloads)
EMBED_BACKEND = os.getenv("SIBAU_EMBED_BACKEND", "st")
EMBED_MODEL = os.getenv("SIBAU_EMBED_MODEL", "intfloat/multilingual-e5-small")
USE_FAISS = os.getenv("SIBAU_USE_FAISS", "0") == "1"
TOP_K = int(os.getenv("SIBAU_TOP_K", "5"))
# Chunks scoring below this are dropped; if nothing is left the answer is "not found".
# The right value depends on the embedding model: run `python -m evaluation.calibrate_threshold`.
MIN_SCORE = float(os.getenv("SIBAU_MIN_SCORE", "0.85" if EMBED_BACKEND == "st" else "0.12"))
GUARDRAIL_NO_CONTEXT = os.getenv("SIBAU_GUARDRAIL", "1") == "1"

# ---- Chunking -----------------------------------------------------------
CHUNK_MAX_WORDS = int(os.getenv("SIBAU_CHUNK_MAX_WORDS", "250"))   # about 330 tokens
CHUNK_OVERLAP_WORDS = int(os.getenv("SIBAU_CHUNK_OVERLAP_WORDS", "40"))

# Documents whose title matches this regex are not indexed (news, newsletters, blank vouchers, private files).
EXCLUDE_DOCS = os.getenv("SIBAU_EXCLUDE", r"newsletter|general fee voucher|announcement|announcemet|alumni association election|siba_?unoff")

# ---- LLM ----------------------------------------------------------------
# "llama_cpp" = local 4-bit GGUF files (laptop, no GPU)   -> demo
# "hf"        = Hugging Face transformers (+ LoRA adapter)  -> Colab / GPU
# "mock"      = fake model for tests and UI development
LLM_BACKEND = os.getenv("SIBAU_LLM_BACKEND", "llama_cpp")
BASE_GGUF = os.getenv("SIBAU_BASE_GGUF", str(ROOT / "models" / "base-q4_k_m.gguf"))
FT_GGUF = os.getenv("SIBAU_FT_GGUF", str(ROOT / "models" / "finetuned-q4_k_m.gguf"))
BASE_HF_ID = os.getenv("SIBAU_BASE_HF_ID", "Qwen/Qwen2.5-1.5B-Instruct")
FT_ADAPTER = os.getenv("SIBAU_FT_ADAPTER", str(ROOT / "models" / "adapter"))
MAX_NEW_TOKENS = int(os.getenv("SIBAU_MAX_NEW_TOKENS", "300"))
TEMPERATURE = float(os.getenv("SIBAU_TEMPERATURE", "0.1"))
