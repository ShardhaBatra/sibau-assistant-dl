# SIBAU Assistant — English research prototype

A Sukkur IBA University information assistant combining official-document retrieval, a Qwen2.5-1.5B LoRA adapter, and conservative answer postprocessing. The active evaluation and interface use English. The historical training dataset also contains Roman Urdu; Roman Urdu generation is outside the present release scope.

**Status:** functional research prototype. Retrieval results are measured; overall answer accuracy is not established. LoRA raw answers still show hallucinations and repetition. Source-field rendering and labelled excerpts mitigate those failures but must not be reported as model improvements. This is not an authoritative university policy service.

## What is included

- 40-source knowledge base; 1,190 unique chunks and a matching 1,190 x 384 E5 embedding matrix.
- Dense E5 + sparse TF-IDF retrieval, BGE reranking, related-section/table routing, and top-five context selection. A separate vector database is unnecessary at this corpus size.
- Program/year fee isolation, PhD admission/progression separation, explicit source-field answers, numerical checks, literal citation recovery and source-excerpt fallback.
- FastAPI chat, checked streaming, persistent history and feedback; Streamlit interface showing answer provenance and mock-backend status.
- Model-free tests, saved English evaluation evidence, reproducible postprocessing replay and an ordinary-LoRA training recipe.

## Quick start: model-free application demo

Python 3.11 is the tested interpreter. From this folder on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-test.txt
python -m scripts.run_demo_backend
```

In a second terminal, activate the same environment and run:

```powershell
python -m streamlit run frontend/app.py
```

Open the displayed local Streamlit URL. The demo uses **fictional sample policies and a mock model**. It builds `.runtime/demo/index` and `.runtime/demo/demo.db`, leaving the real index and chat database untouched. It does not demonstrate trained-model accuracy.

## Run with the university index and real model

1. Install `requirements.txt`; validate the committed index with `python -m scripts.validate_index`. Do not rebuild only one component of the index.
2. Copy `.env.example` to `.env`; do not commit `.env`.
3. Choose `SIBAU_LLM_BACKEND=llama_cpp` for local GGUF inference and install `requirements-llama.txt`. The fine-tuned file is expected at `models/gguf/sibau-qwen-1.5b-checkpoint170-Q4_K_M.gguf`; supply the corresponding base GGUF for base-model modes. Override paths in `.env` as needed.
4. Alternatively, choose `SIBAU_LLM_BACKEND=hf`, install `requirements-hf.txt` on a suitable GPU runtime, and place the checkpoint-170 adapter at `models/checkpoint-170`. Qwen base weights are downloaded separately.
5. Start `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`, then the Streamlit command above.

Weights are not distributed in the source release. A fresh checkout needs the trained adapter or GGUF supplied separately. `mock` remains a demo backend, not a replacement for those weights. Initial E5/BGE downloads and CPU reranking can be slow; the returned Colab timings do not describe laptop performance.

Modes A/C use base/fine-tuned models without retrieval. Modes B/D add retrieval and system postprocessing. A source-field shortcut can answer without a model call; the API records `model_called` and `answer_origin`. RAG streaming buffers the draft until postprocessing finishes. Existing database rows are preserved when provenance columns are added at startup.

## Actual retrieval results

Corrected English development benchmark: 52 questions, including 48 answerable and four unanswerable.

| Metric | V2 | V3 | V3.1 | V3.2 |
|---|---:|---:|---:|---:|
| Hit at rank 1 | 29/48 | 30/48 | 29/48 | 32/48 |
| Hit within top 5 | 45/48 | 45/48 | 47/48 | 47/48 |
| Complete canonical evidence bundle | 40/48 | 42/48 | 44/48 | 44/48 |
| Mean canonical evidence recall | 88.89% | 90.62% | 95.14% | 95.14% |

V3.2 top-five coverage is **97.92% retrieval coverage**, not answer accuracy. This benchmark has guided development and is not an untouched test. Equivalent supporting passages can be penalized by canonical-ID scoring.

## Answer generation and current safeguards

The returned V3.3 GPU experiment produced 104 raw answers. Its final answers used six source-field renderers, 41 excerpts, four guard refusals and one false refusal per model; base/LoRA final answers were identical on all 52 questions. Those outcomes do not establish a LoRA benefit.

V3.4 replays the same raw outputs locally through revised postprocessing. It repairs known excerpt-selection and time-format failures while keeping the six renderers and guard outcomes unchanged. Most responses remain labelled excerpts; their completeness still requires review. See [evaluation details](docs/EVALUATION.md), [release status](docs/RELEASE_STATUS.md), and [methodology](docs/METHODOLOGY.md).

## Validation and reproduction

```powershell
python -m pip install -r requirements-test.txt
python -m pytest tests -q
python -m scripts.validate_index
python -m training.train_lora --check-data
```

The complete test suite includes API chat/history/feedback/streaming, database migration, index/benchmark consistency, postprocessing and UI feedback reruns. Tests use mock generation and synthetic retrieval; they do not run E5, BGE or Qwen.

The saved-output replay reads local experiment archives, not models:

```powershell
python -m evaluation.replay_postprocessing_v34
```

Original result and model-containing Colab ZIPs remain local. A clean source checkout can rerun postprocessing using the verified weight-free fixtures in `evaluation/frozen_generation_v33/`. Source release archives deliberately omit model weights, credentials, chat databases, local environments and historical personal report files.

## Training

`training/train_lora.py` transcribes the ordinary-LoRA recipe used in the project notebook: FP32 base with FP16 AMP, r=16, alpha=32, dropout 0.05, seven projection modules, LR 1e-4, batch 1, accumulation 8, three epochs and completion-only loss at maximum 2,304 tokens. Run it only in Colab/GPU with a new output directory. The retained `training/train_qlora.py` is an alternative recipe and does not describe the original training run.

```python
# GPU/Colab only; not part of local validation.
# pip install -r requirements-train.txt
# python -m training.train_lora --out models/new_lora_run
```

The historical best checkpoint was checkpoint-170 with validation loss approximately 1.20576. That loss is not an accuracy score. The historical base commit was not recorded, so byte-identical retraining is not promised.

## Structure

`sibau/` contains ingestion, retrieval, prompts, generation and grounding. `backend/` and `frontend/` implement the application. `data/` and `index/` hold source/QA data and the frozen index. `training/`, `evaluation/`, `colab/` and `tests/` hold experimental code and checks. `docs/` records methodology, evidence and known limits.

Use original university sources and the relevant office to resolve dated or conflicting policies. Official document rights remain with their respective owners; this release does not grant a new license to university documents or model weights.
