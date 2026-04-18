from __future__ import annotations

import re
from dataclasses import dataclass

from tbr_rag.data.schemas import MedicalSample


@dataclass(slots=True)
class ScoredAnswers:
    direct_answer: str
    rag_answer: str
    g_direct: int
    g_rag: int


class AnswerScorer:
    """Simple but explicit answer-matching utility.

    This is still lighter than a full medical evaluator, but it is already more
    useful than a placeholder because:
    - it normalizes punctuation and whitespace
    - it supports exact match
    - it supports containment fallback for short answers
    """

    @classmethod
    def score(cls, sample: MedicalSample, direct_answer: str, rag_answer: str) -> ScoredAnswers:
        reference = cls.normalize(sample.answer)
        return ScoredAnswers(
            direct_answer=direct_answer,
            rag_answer=rag_answer,
            g_direct=int(cls.is_correct(reference, direct_answer)),
            g_rag=int(cls.is_correct(reference, rag_answer)),
        )

    @staticmethod
    def normalize(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s]+", " ", text)
        return " ".join(text.split())

    @classmethod
    def is_correct(cls, reference: str, prediction: str) -> bool:
        pred = cls.normalize(prediction)
        if pred == reference:
            return True
        if len(reference.split()) <= 5 and reference in pred:
            return True
        return False
