"""Central configuration. Values can be overridden with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load local .env if python-dotenv is installed. Real environment variables win.
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass

RAW_DIR = Path(os.getenv("SIBAU_RAW_DIR", ROOT / "data" / "raw"))
QA_DIR = Path(os.getenv("SIBAU_QA_DIR", ROOT / "data" / "qa"))
INDEX_DIR = Path(os.getenv("SIBAU_INDEX_DIR", ROOT / "index"))
DB_PATH = Path(os.getenv("SIBAU_DB_PATH", ROOT / "sibau.db"))

# Retrieval
EMBED_BACKEND = os.getenv("SIBAU_EMBED_BACKEND", "st")
EMBED_MODEL = os.getenv("SIBAU_EMBED_MODEL", "intfloat/multilingual-e5-small")
TOP_K = int(os.getenv("SIBAU_TOP_K", "5"))
# Legacy dense threshold retained for explicit search(min_score=...) calls.
# V2.1 does not reject normal SentenceTransformers queries at this threshold.
MIN_SCORE = float(os.getenv("SIBAU_MIN_SCORE", "0.85" if EMBED_BACKEND == "st" else "0.05"))
GUARDRAIL_NO_CONTEXT = os.getenv("SIBAU_GUARDRAIL", "1") == "1"

# Chunking / ingestion
CHUNK_MAX_WORDS = int(os.getenv("SIBAU_CHUNK_MAX_WORDS", "250"))
CHUNK_OVERLAP_WORDS = int(os.getenv("SIBAU_CHUNK_OVERLAP_WORDS", "40"))
EXCLUDE_DOCS = os.getenv(
    "SIBAU_EXCLUDE",
    r"newsletter|general fee voucher|announcement|announcemet|alumni association election|siba_?unoff",
)

# LLM backend: llama_cpp, hf, or mock
LLM_BACKEND = os.getenv("SIBAU_LLM_BACKEND", "llama_cpp").strip().lower()
BASE_GGUF = os.getenv("SIBAU_BASE_GGUF", str(ROOT / "models" / "base-q4_k_m.gguf"))
FT_GGUF = os.getenv("SIBAU_FT_GGUF", str(ROOT / "models" / "gguf" / "sibau-qwen-1.5b-checkpoint170-Q4_K_M.gguf"))
BASE_HF_ID = os.getenv("SIBAU_BASE_HF_ID", "Qwen/Qwen2.5-1.5B-Instruct")
FT_ADAPTER = os.getenv("SIBAU_FT_ADAPTER", str(ROOT / "models" / "checkpoint-170"))
MAX_NEW_TOKENS = int(os.getenv("SIBAU_MAX_NEW_TOKENS", "300"))
TEMPERATURE = float(os.getenv("SIBAU_TEMPERATURE", "0.0"))
LLAMA_N_CTX = int(os.getenv("SIBAU_LLAMA_N_CTX", "4096"))
LLAMA_N_THREADS = int(os.getenv("SIBAU_LLAMA_N_THREADS", str(max(1, (os.cpu_count() or 4) - 1))))
