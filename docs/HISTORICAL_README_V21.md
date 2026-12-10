Historical snapshot. Superseded by the root README and docs/EVALUATION.md.

# SIBAU Assistant — Deep Learning Project

A university information assistant built around retrieval-augmented generation (RAG), with four configurations planned for comparison:

- **A — Prompt-only:** base language model without retrieval.
- **B — RAG-only:** base language model with retrieved university context.
- **C — Fine-tuning-only:** fine-tuned language model without retrieval.
- **D — RAG + Fine-tuning:** fine-tuned language model with retrieved university context.

## Current implementation status

Done and measured:
- PDF/TXT/Markdown and scraped JSONL ingestion, section-aware chunking (40 documents, 935 chunks).
- Retrieval with multilingual-e5-small embeddings, refusal guardrail (similarity threshold 0.85), FastAPI backend and Streamlit frontend.
- Verified-style Q&A dataset: 467 pairs (441 answerable, 26 unanswerable, 334 English, 133 Roman Urdu), split by group into 339 train / 48 validation / 80 test.
- LoRA fine-tuning of Qwen2.5-1.5B-Instruct on Google Colab (fp32 base weights with LoRA r=16, alpha=32, 3 epochs; this is LoRA, not 4-bit QLoRA).
- Evaluation of base+RAG versus fine-tuned+RAG on the 80 test questions (see Results).
- `sibau/patches.py`: demo improvements (hybrid retrieval, cross-encoder reranker, number guard, Roman Urdu fallback).

Not done:
- Modes A (base only) and C (fine-tuned only) were not measured.
- An end-to-end evaluation with the real retriever (`python -m evaluation.run_eval`) and manual rating of answers.
- The test set has only 6 unanswerable questions; the Roman Urdu answers of the 1.5B model are weak.
- GGUF export for running the fine-tuned model on a laptop. The real fine-tuned model currently runs on a Colab GPU; on a laptop the app uses the mock model (it quotes the top chunk and is only for checking retrieval and the interface).

## Results (80 held-out test questions)

Each question was given its correct source chunks plus two random chunks, so this tests answer generation, not the retriever.

| Metric | Base + RAG (B) | Fine-tuned + RAG (D) |
| --- | --- | --- |
| Correct refusal on unanswerable (of 6) | 3 | 4 |
| Wrongful refusal on answerable (of 74) | 2 | 0 |
| Numbers matching reference, all | 0.38 | 0.74-0.76 |
| Numbers matching, English | 0.38 | 0.76-0.79 |
| Numbers matching, Roman Urdu | 0.37 | 0.70 |

The fine-tuned model was run twice (0.76 and 0.74). "Numbers matching" is a crude proxy: the share of the reference answer's numbers found in the model answer.

Known issues: with the real retriever some questions get the wrong chunks, the model sometimes states numbers that are not in its context, and the 2020-21 Handbook/Prospectus can disagree with the 2024 Examination Regulations. Confirm important rules with the university office.

## Project structure

```text
backend/       FastAPI application
frontend/      Streamlit interface
sibau/         ingestion, chunking, retrieval, LLM and RAG pipeline
data/raw/      original university sources and scraped JSONL
data/sample/   fictional sample data used only by tests
index/         generated chunks and retrieval index
scripts/       supervised fine-tuning dataset preparation
training/      LoRA/QLoRA training scripts and model export (the Colab run used plain LoRA)
evaluation/    evaluation and threshold calibration
tests/         automated tests
```

## 1. Setup on Windows

Run commands from the project root (the folder containing this README):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

## 2. PDF OCR setup

The ingestion code uses PyMuPDF for PDF extraction and can OCR scanned pages with Tesseract.

1. Install the Tesseract OCR desktop application separately. Installing the Python package `pytesseract` alone is not sufficient.
2. If Tesseract is not on PATH, set its executable path in PowerShell:

```powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

3. OCR is optional for PDFs with selectable text. Use `--ocr` when you want the ingestion script to OCR pages that have little/no selectable text.

## 3. Build the university knowledge base

The ingestion script merges:
- Records from `data/raw/sibau_documents.jsonl`.
- Additional PDFs, TXT and Markdown files in `data/raw/` that are not already represented in the JSONL.
- Same-name TXT companions in preference to their PDF when a human-checked transcription is available. The original PDF is retained as the official source file.

Run from the project root:

```powershell
python -m sibau.ingest --ocr
```

This creates:
- `index/chunks.jsonl`
- `index/ingestion_report.json`

`--extract-tables` enables PyMuPDF table detection on local PDFs. It is slower, so only enable it if table extraction is needed:

```powershell
python -m sibau.ingest --ocr --extract-tables
```

**Review chunks before building embeddings.** OCR text should be checked carefully for amounts, dates, tables and policy clauses. The current fee structure and fee-refund policy have same-name human-checked TXT companions to avoid noisy OCR. The unofficial personal transcript file is deliberately excluded from the knowledge-base index and from the shareable project ZIP for privacy. Your original uploaded ZIP remains unchanged; keep any personal copy outside the project before sharing it.

## 4. Build the retrieval index

For a quick offline development run with TF-IDF:

```powershell
$env:SIBAU_EMBED_BACKEND = "tfidf"
python -m sibau.build_index
```

For the intended multilingual embedding model:

```powershell
$env:SIBAU_EMBED_BACKEND = "st"
python -m sibau.build_index
```

The Sentence-Transformers model downloads on first use. The generated `index/meta.json` records which backend/model created the index; query-time loading uses that saved metadata.

## 5. Run automated tests

```powershell
$env:SIBAU_EMBED_BACKEND = "tfidf"
$env:SIBAU_LLM_BACKEND = "mock"
pytest -q
```

These tests verify the sample/mock workflow. Passing tests do **not** prove that the real Qwen model or LoRA training works; see Results above.

## 6. Run the application

Start the backend in one terminal:

```powershell
uvicorn backend.main:app --reload --port 8000
```

Start the frontend in another terminal:

```powershell
streamlit run frontend/app.py
```

A real language model must be configured for real answer generation. The mock backend is for development/tests only.

## 7. Fine-tuning, evaluation and the real model (Colab)

Prepare the splits (already included in `data/qa/sft/`):

```powershell
python -m scripts.build_sft_data --qa data/qa/qa.jsonl
```

Training and the base-vs-fine-tuned comparison were run in a Colab notebook (`Untitled11.ipynb`, rename it to `notebooks/train_eval.ipynb`). The adapter is stored in Google Drive, not in this repository.

To try the real model on Colab (GPU runtime):

```python
from google.colab import drive; drive.mount("/content/drive")
!git clone https://github.com/ShardhaBatra/sibau-assistant-dl /content/sibau
!pip install -q sentence-transformers pypdf pymupdf
import os, sys
sys.path.insert(0, "/content/sibau"); os.chdir("/content/sibau")
os.environ["SIBAU_LLM_BACKEND"] = "hf"
os.environ["SIBAU_EMBED_BACKEND"] = "st"
os.environ["SIBAU_FT_ADAPTER"] = "/content/drive/MyDrive/sibau/adapter"
import sibau.patches
from sibau import pipeline
print(pipeline.answer("How many courses can I withdraw from in a semester?", "D")["answer"])
```

End-to-end evaluation of modes A-D with the real retriever (Colab, after the environment variables above):

```bash
python -m evaluation.run_eval --modes A B C D
```

On a laptop without a GPU set `SIBAU_RERANK=0` before importing `sibau.patches`, or use the mock model (`SIBAU_LLM_BACKEND=mock`) to check retrieval and the interface only.

## Important document-version note

Both the 2023 and 2024 examination-regulation documents are currently retained in the source/index set. The 2024 record says it applies from Summer 2024, while the 2023 document says Spring 2023. Review whether the 2023 copy should remain as historical reference or be excluded from active retrieval before final demonstration.

---

## V2.1 local integration (Windows)

V2.1 is integrated into the package rather than activated through a monkey-patch import.
The normal `pipeline.answer()` and FastAPI `/chat` routes now use the same hybrid retriever.

### What changed

- Dense E5 retrieval and TF-IDF keyword retrieval generate a union of candidates.
- The old premature `MIN_SCORE=0.85` rejection is removed from normal SentenceTransformers search.
- An optional BGE cross-encoder reranks the candidate pool (`SIBAU_RERANK=1`).
- English domain terminology expansion covers examination instructions, complaints, fees,
  QAC, PhD admission/progression, library fines, attendance exceptions and related topics.
- Explicit evidence checks refuse unsupported Pharm-D, swimming-pool and year-specific fee claims.
- Numeric-string checks return warnings; they are not presented as proof of factual correctness.
- The Streamlit UI displays source IDs, dense/reranker scores and evidence warnings.
- `scripts/validate_index.py` checks that chunks and embedding rows remain aligned.

### Windows setup

Use Python 3.11 for the most predictable compatibility with the optional native inference packages.

```cmd
cd /d D:\sibau-assistant-dl
py -3.11 -m venv .venv311
.venv311\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

Validate the existing index before starting the application:

```cmd
python -m scripts.validate_index
```

The index loader checks that `chunks.jsonl` and `embeddings.npy` have matching row counts and unique IDs.

### Smoke-test the frontend and backend

The example `.env` uses `SIBAU_LLM_BACKEND=mock`. This confirms that the frontend, API,
retrieval, citations, feedback and database routes work, but mock mode does not produce
real Qwen answers.

For a low-resource first run, edit `.env` and set:

```ini
SIBAU_LLM_BACKEND=mock
SIBAU_RERANK=0
```

Start the backend in Command Prompt window 1:

```cmd
.venv311\Scripts\activate
uvicorn backend.main:app --reload --port 8000
```

Start the frontend in Command Prompt window 2:

```cmd
cd /d D:\sibau-assistant-dl
.venv311\Scripts\activate
streamlit run frontend/app.py
```

Open the Streamlit URL printed in the terminal (normally `http://localhost:8501`).

### Enable real local inference

The repository does not contain model weights. Do not commit model weights or adapter files.

**Option A – llama.cpp / GGUF**

Install the optional backend:

```cmd
pip install -r requirements-llama.txt
```

Place compatible GGUF files locally (or set their paths in `.env`):

```ini
SIBAU_LLM_BACKEND=llama_cpp
SIBAU_BASE_GGUF=models/base-q4_k_m.gguf
SIBAU_FT_GGUF=models/finetuned-q4_k_m.gguf
```

The fine-tuned GGUF must be exported/merged from the correct base model and checkpoint-170.
A LoRA adapter directory is not itself a GGUF model.

**Option B – Hugging Face + LoRA**

Use a compatible PyTorch/Transformers/PEFT environment and copy the base model/cache and
checkpoint-170 adapter to local storage. Configure:

```ini
SIBAU_LLM_BACKEND=hf
SIBAU_BASE_HF_ID=Qwen/Qwen2.5-1.5B-Instruct
SIBAU_FT_ADAPTER=D:/models/sibau/checkpoint-170
```

BitsAndBytes GPU support on Windows depends on the installed CUDA/PyTorch/package combination.
If that combination is unsupported, use a supported Linux/Colab environment or export a GGUF
for llama.cpp instead.

### Tests

Run the tests without loading a real language model:

```cmd
set SIBAU_LLM_BACKEND=mock
set SIBAU_RERANK=0
pytest -q
```

### Git safety

- Do not commit `.env`, model weights, `.venv*`, local experiment ZIPs or the SQLite runtime database.
- `sibau.db` may contain local chat history and feedback. It is ignored in V2.1; because it
  was already tracked in the earlier repository, untrack it once (without deleting your local copy):

```cmd
git rm --cached sibau.db
```

- The local 1,190-chunk index must be committed as a consistent set:
  `index/chunks.jsonl`, `index/embeddings.npy`, `index/meta.json`, and `index/chunk_report.txt`.
- The Colab 935-chunk IDs must not be copied into this local index. See
  `evaluation/local_verified_evidence.json` for local-index evidence mappings.
