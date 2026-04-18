from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tbr_rag.data.schemas import (
    MedicalSample,
    MixedPreferenceSummary,
    PreferenceArm,
    PreferenceRecord,
    PredictionRecord,
    RetrievedDocument,
    RetrievalRecord,
    ThoughtRecord,
)
from tbr_rag.utils.jsonl import dump_jsonl, load_jsonl


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def load_samples(path: str) -> list[MedicalSample]:
    return [MedicalSample(**item) for item in load_jsonl(path)]


def save_samples(path: str, samples: Iterable[MedicalSample]) -> None:
    dump_jsonl(path, [sample.to_dict() for sample in samples])


def load_retrieval_records(path: str) -> list[RetrievalRecord]:
    rows: list[RetrievalRecord] = []
    for record in load_jsonl(path):
        rows.append(
            RetrievalRecord(
                sample_id=record["sample_id"],
                query_type=record["query_type"],
                query_text=record.get("query_text"),
                topk_docs=[RetrievedDocument(**doc) for doc in record["topk_docs"]],
                retrieval_stage=record["retrieval_stage"],
                metadata=record.get("metadata", {}),
            )
        )
    return rows


def save_retrieval_records(path: str, rows: Iterable[RetrievalRecord]) -> None:
    dump_jsonl(path, [row.to_dict() for row in rows])


def load_thought_records(path: str) -> list[ThoughtRecord]:
    rows: list[ThoughtRecord] = []
    for record in load_jsonl(path):
        rows.append(
            ThoughtRecord(
                sample_id=record["sample_id"],
                thought_id=record["thought_id"],
                thought=record["thought"],
                direct_answer=record["direct_answer"],
                rag_answer=record["rag_answer"],
                g_direct=record["g_direct"],
                g_rag=record["g_rag"],
                retrieved_docs=[RetrievedDocument(**doc) for doc in record["retrieved_docs"]],
                sampling_metadata=record.get("sampling_metadata", {}),
                answer_metadata=record.get("answer_metadata", {}),
            )
        )
    return rows


def save_thought_records(path: str, rows: Iterable[ThoughtRecord]) -> None:
    dump_jsonl(path, [row.to_dict() for row in rows])


def load_preference_records(path: str) -> list[PreferenceRecord]:
    rows: list[PreferenceRecord] = []
    for record in load_jsonl(path):
        rows.append(
            PreferenceRecord(
                sample_id=record["sample_id"],
                pair_type=record["pair_type"],
                chosen=PreferenceArm(**record["chosen"]),
                rejected=PreferenceArm(**record["rejected"]),
                metadata=record.get("metadata", {}),
            )
        )
    return rows


def save_preference_records(path: str, rows: Iterable[PreferenceRecord]) -> None:
    dump_jsonl(path, [row.to_dict() for row in rows])


def save_mixed_summary(path: str, summary: MixedPreferenceSummary) -> None:
    dump_jsonl(path, [summary.to_dict()])


def save_prediction_records(path: str, rows: Iterable[PredictionRecord]) -> None:
    dump_jsonl(path, [row.to_dict() for row in rows])
