from __future__ import annotations

from collections import Counter

from sklearn.metrics import roc_auc_score


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_text(prediction) == normalize_text(reference))


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_vqa_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    accuracy = sum(exact_match(p, r) for p, r in zip(predictions, references)) / max(len(predictions), 1)
    f1 = sum(token_f1(p, r) for p, r in zip(predictions, references)) / max(len(predictions), 1)
    auroc = _safe_auroc([exact_match(p, r) for p, r in zip(predictions, references)])
    return {"accuracy": accuracy, "f1": f1, "auroc": auroc}


def _safe_auroc(scores: list[float]) -> float:
    try:
        labels = [1 for _ in scores] + [0 for _ in scores]
        merged_scores = scores + [0.0 for _ in scores]
        return float(roc_auc_score(labels, merged_scores))
    except Exception:
        return 0.0
