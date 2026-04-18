# TBR-RAG

TBR-RAG is a research-oriented codebase for implementing **Think Before Retrieval** in medical multimodal RAG.

This repository is intentionally focused on the TBR-RAG pipeline only. It does **not** attempt to reproduce every baseline from prior work. Instead, it provides a clean and extensible structure for:

- unified medical multimodal data loading
- image-driven retrieval for visual alignment pairs
- thought-guided retrieval for thought guidance and retrieval utility pairs
- mixed preference dataset construction
- DPO-ready training data export
- future integration with Med-LVLM backbones such as LLaVA-Med

## Project Goals

The implementation follows the method split below:

- **Visual Alignment**
  - retrieval query comes from the **image**
  - used to build preference pairs that penalize image-agnostic answering
- **Thought Guidance**
  - retrieval query comes from the **generated thought**
  - used to reward thoughts that support both direct reasoning and useful retrieval
- **Retrieval Utility**
  - retrieval query comes from the **generated thought**
  - used to reward cases where retrieval helps when direct reasoning fails

## Repository Structure

```text
.
├── configs/
│   ├── dpo.yaml
│   ├── paths.yaml
│   ├── retrieval.yaml
│   └── thought.yaml
├── scripts/
│   ├── build_preferences.sh
│   ├── prepare_data.sh
│   └── train_dpo.sh
├── src/tbr_rag/
│   ├── data/
│   │   ├── io.py
│   │   └── schemas.py
│   ├── pipelines/
│   │   ├── build_preferences.py
│   │   └── export_dpo_data.py
│   ├── preference/
│   │   └── builders.py
│   ├── retriever/
│   │   ├── base.py
│   │   └── simple.py
│   ├── thought/
│   │   ├── sampler.py
│   │   └── scorer.py
│   ├── train/
│   │   └── dpo.py
│   ├── utils/
│   │   ├── config.py
│   │   └── jsonl.py
│   └── __init__.py
├── requirements.txt
└── README.md
```

## Core Data Flow

### 1. Prepare unified samples

All datasets should be normalized into a shared sample format:

```json
{
  "sample_id": "mimic_0001",
  "task": "vqa",
  "domain": "radiology",
  "image_path": "data/raw/mimic/images/xxx.png",
  "question": "What abnormality is shown?",
  "answer": "Pleural effusion",
  "report": "..."
}
```

### 2. Build retrieval results

- For visual alignment, retrieval uses the **image-side query**
- For thought guidance and retrieval utility, retrieval uses the **thought text**

Each retrieval result is stored as a JSONL record with `query_type`, `topk_docs`, and metadata.

### 3. Sample thoughts and score them

For each sample:

- generate multiple candidate thoughts
- answer directly with each thought
- retrieve with each thought
- answer again with retrieved documents
- compute:
  - `g_direct`
  - `g_rag`

### 4. Build preference pairs

The repository provides builders for:

- `visual_alignment`
- `thought_guidance`
- `retrieval_utility`

These are merged into one mixed preference dataset for DPO.

### 5. Export DPO-ready data

The final export format contains:

- prompt
- chosen response
- rejected response
- pair type
- source metadata

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/Xiwei-web/TBR-RAG.git
cd TBR-RAG
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
```

### 2. Prepare unified input data

Place your normalized JSONL file under `data/processed/train/samples.jsonl`.

Example:

```bash
mkdir -p data/processed/train
```

The code assumes each line matches `MedicalSample` in [`src/tbr_rag/data/schemas.py`](src/tbr_rag/data/schemas.py).

### 3. Build preference pairs

```bash
bash scripts/build_preferences.sh
```

This pipeline:

- reads unified samples
- builds visual alignment pairs from image retrieval
- samples thoughts
- scores `g_direct` and `g_rag`
- builds thought-guidance pairs
- builds retrieval-utility pairs
- writes mixed pairs and DPO export files

### 4. Prepare DPO training

```bash
bash scripts/train_dpo.sh
```

The current repository includes a **training scaffold** rather than a full model-specific implementation. You can plug in your chosen Med-LVLM backbone in [`src/tbr_rag/train/dpo.py`](src/tbr_rag/train/dpo.py).

## Main Python Modules

### `src/tbr_rag/data/`

- `schemas.py`
  - defines the canonical data objects used across the project
- `io.py`
  - handles JSONL loading and saving for unified samples and pipeline artifacts

### `src/tbr_rag/retriever/`

- `base.py`
  - common retriever interface
- `simple.py`
  - a lightweight placeholder retriever with a clean API for later replacement by a domain-aware retriever

### `src/tbr_rag/thought/`

- `sampler.py`
  - thought generation interface and simple template-backed mock implementation
- `scorer.py`
  - computes `g_direct` and `g_rag` from answer matches

### `src/tbr_rag/preference/`

- `builders.py`
  - constructs all three preference pair types

### `src/tbr_rag/pipelines/`

- `build_preferences.py`
  - orchestration pipeline for TBR-RAG data construction
- `export_dpo_data.py`
  - converts mixed pairs into a DPO-ready JSONL format

### `src/tbr_rag/train/`

- `dpo.py`
  - model training scaffold with clear extension points for PEFT, tokenizer setup, prompt formatting, and trainer integration

## Recommended Development Order

If you want to extend this repository step by step, the recommended order is:

1. implement dataset-specific preprocessing into unified JSONL
2. replace the placeholder retriever with the actual image-report retriever
3. replace the placeholder thought sampler with backbone-based generation
4. plug in your Med-LVLM for answer generation
5. connect DPO training to the chosen model stack
6. add evaluation scripts for VQA and report generation

## Notes

- This initial version emphasizes **clean interfaces** and **method-faithful data flow**
- It is designed so we can fill in real retrieval, generation, and training code incrementally
- The current code is intentionally safe to read and modify before expensive model integration

## License

This repository currently has no explicit license file. Add one before public redistribution if needed.
