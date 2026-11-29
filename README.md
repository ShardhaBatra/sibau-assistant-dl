# SIBAU Assistant — Deep Learning Project

A university information assistant built around retrieval-augmented generation (RAG), with four configurations planned for comparison:

- **A — Prompt-only:** base language model without retrieval.
- **B — RAG-only:** base language model with retrieved university context.
- **C — Fine-tuning-only:** fine-tuned language model without retrieval.
- **D — RAG + Fine-tuning:** fine-tuned language model with retrieved university context.

## Current implementation status

Implemented in the project:
- PDF/TXT/Markdown and scraped JSONL ingestion.
- Page-aware chunking and source metadata.
- TF-IDF and Sentence-Transformers retrieval backends.
- RAG pipeline, refusal guardrail, FastAPI backend, and Streamlit frontend.
- QLoRA training and evaluation scripts (actual training and model inference still need to be run and measured).
- Automated tests for the mock/TF-IDF development path.

Not yet completed:
- The real SIBAU QA dataset in `data/qa/qa.jsonl`.
- Actual QLoRA training and saved adapter.
- Real-model evaluation of all four modes.

## Project structure

```text
backend/       FastAPI application
frontend/      Streamlit interface
sibau/         ingestion, chunking, retrieval, LLM and RAG pipeline
data/raw/      original university sources and scraped JSONL
data/sample/   fictional sample data used only by tests
index/         generated chunks and retrieval index
scripts/       supervised fine-tuning dataset preparation
training/      QLoRA training and model export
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

These tests verify the sample/mock workflow. Passing tests do **not** prove that the real Qwen model or QLoRA training has run successfully.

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

## 7. Fine-tuning and evaluation — next stages

Prepare at least 200 verified question-answer examples in `data/qa/qa.jsonl` before training. Answers must be checked against official sources; do not invent missing university rules. Keep test examples out of training data.

Then follow the scripts in `scripts/`, `training/`, and `evaluation/` to prepare SFT splits, run QLoRA, evaluate modes A–D, and report measured results. Do not report expected or fabricated performance values as experimental results.

## Important document-version note

Both the 2023 and 2024 examination-regulation documents are currently retained in the source/index set. The 2024 record says it applies from Summer 2024, while the 2023 document says Spring 2023. Review whether the 2023 copy should remain as historical reference or be excluded from active retrieval before final demonstration.
