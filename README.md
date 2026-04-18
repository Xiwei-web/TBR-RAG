# TBR-RAG


### Model loading

[`src/tbr_rag/model/llava_med.py`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/src/tbr_rag/model/llava_med.py) 
The config file is [`configs/model.yaml`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/configs/model.yaml).  
Right now the model path fields are intentionally empty strings:

```yaml
model:
  model_name_or_path: ""
  processor_name_or_path: ""
  tokenizer_name_or_path: ""
```

Before running, replace them with your real local checkpoint path.

### TBR-RAG preference construction

[`src/tbr_rag/preference/builders.py`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/src/tbr_rag/preference/builders.py) implements:

- `visual_alignment`
  - retrieval query comes from the image branch
- `thought_guidance`
  - retrieval query comes from thought
  - chosen when `g_direct = 1` and `g_rag = 1`
- `retrieval_utility`
  - retrieval query comes from thought
  - chosen when `g_direct = 0` and `g_rag = 1`

[`src/tbr_rag/preference/mixer.py`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/src/tbr_rag/preference/mixer.py) mixes the three pair sources into a single DPO dataset.

### Thought-guided generation pipeline

[`src/tbr_rag/thought/generator.py`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/src/tbr_rag/thought/generator.py) runs:

- thought generation from image + question
- thought-based retrieval
- direct answer generation
- retrieval-augmented answer generation
- `g_direct / g_rag` scoring

### DPO training

[`src/tbr_rag/train/dpo.py`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/src/tbr_rag/train/dpo.py) uses a custom multimodal DPO loop instead of only a generic trainer entry.

Supporting files:

- [`src/tbr_rag/train/dpo_utils.py`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/src/tbr_rag/train/dpo_utils.py)
- [`src/tbr_rag/train/trainer_utils.py`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/src/tbr_rag/train/trainer_utils.py)

### Evaluation

[`src/tbr_rag/eval/evaluate.py`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/src/tbr_rag/eval/evaluate.py) supports:

- plain evaluation
- retrieval-augmented evaluation
- thought-guided retrieval for evaluation
- optional LoRA adapter loading before inference


## Full Pipeline

### 1. Prepare unified samples

Convert all datasets into the schema in [`src/tbr_rag/data/schemas.py`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/src/tbr_rag/data/schemas.py).

Recommended locations:

- `data/processed/train/samples.jsonl`
- `data/processed/val/samples.jsonl`
- `data/processed/test/samples.jsonl`

### 2. Build preference data

```bash
bash scripts/build_preferences.sh
```

This creates:

- visual retrieval records
- thought records
- visual alignment pairs
- thought guidance pairs
- retrieval utility pairs
- mixed pairs
- DPO export data

### 3. Train with DPO

```bash
bash scripts/train_dpo.sh
```

This uses:

- [`configs/model.yaml`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/configs/model.yaml)
- [`configs/dpo.yaml`](/Users/liuxiwei/Downloads/course/NLP806/code/TBR-RAG/configs/dpo.yaml)
- exported DPO data under `outputs/preferences/dpo_train.jsonl`

### 4. Evaluate

```bash
bash scripts/evaluate.sh
```

This writes:

- `outputs/eval/predictions.jsonl`
- `outputs/eval/metrics.json`

