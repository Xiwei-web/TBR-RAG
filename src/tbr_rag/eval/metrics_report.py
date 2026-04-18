from __future__ import annotations

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer


def bleu_score(prediction: str, reference: str) -> float:
    return sentence_bleu(
        [reference.split()],
        prediction.split(),
        smoothing_function=SmoothingFunction().method1,
    )


def rouge_l(prediction: str, reference: str) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    return scorer.score(reference, prediction)["rougeL"].fmeasure


def meteor(prediction: str, reference: str) -> float:
    return meteor_score([reference.split()], prediction.split())


def compute_report_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    bleu = sum(bleu_score(p, r) for p, r in zip(predictions, references)) / max(len(predictions), 1)
    rouge = sum(rouge_l(p, r) for p, r in zip(predictions, references)) / max(len(predictions), 1)
    met = sum(meteor(p, r) for p, r in zip(predictions, references)) / max(len(predictions), 1)
    return {"bleu": bleu, "rouge_l": rouge, "meteor": met}
