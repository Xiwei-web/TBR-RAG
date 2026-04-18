from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


TaskType = Literal["vqa", "report_generation"]
PairType = Literal["visual_alignment", "thought_guidance", "retrieval_utility"]
QueryType = Literal["image", "thought"]


@dataclass(slots=True)
class MedicalSample:
    sample_id: str
    task: TaskType
    domain: str
    image_path: str
    question: str
    answer: str
    report: str | None = None
    patient_id: str | None = None
    study_id: str | None = None
    split: str = "train"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RetrievedDocument:
    doc_id: str
    text: str
    score: float
    image_path: str | None = None
    source_dataset: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RetrievalRecord:
    sample_id: str
    query_type: QueryType
    query_text: str | None
    topk_docs: list[RetrievedDocument]
    retrieval_stage: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["topk_docs"] = [doc.to_dict() for doc in self.topk_docs]
        return payload


@dataclass(slots=True)
class ThoughtRecord:
    sample_id: str
    thought_id: str
    thought: str
    direct_answer: str
    rag_answer: str
    g_direct: int
    g_rag: int
    retrieved_docs: list[RetrievedDocument]
    sampling_metadata: dict[str, Any] = field(default_factory=dict)
    answer_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["retrieved_docs"] = [doc.to_dict() for doc in self.retrieved_docs]
        return payload


@dataclass(slots=True)
class PreferenceArm:
    prompt: str
    response: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PreferenceRecord:
    sample_id: str
    pair_type: PairType
    chosen: PreferenceArm
    rejected: PreferenceArm
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "pair_type": self.pair_type,
            "chosen": self.chosen.to_dict(),
            "rejected": self.rejected.to_dict(),
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class MixedPreferenceSummary:
    num_visual_alignment_pairs: int
    num_thought_guidance_pairs: int
    num_retrieval_utility_pairs: int
    num_total_pairs: int
    mixing_strategy: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PredictionRecord:
    sample_id: str
    task: TaskType
    prediction: str
    reference: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
