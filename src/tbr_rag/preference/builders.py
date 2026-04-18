from __future__ import annotations

from collections import defaultdict

from tbr_rag.data.schemas import (
    MedicalSample,
    PreferenceArm,
    PreferenceRecord,
    RetrievalRecord,
    ThoughtRecord,
)
from tbr_rag.model.prompts import format_visual_alignment_prompt


def build_visual_alignment_pair(sample: MedicalSample, retrieval: RetrievalRecord) -> PreferenceRecord:
    """Image retrieval branch for visual alignment.

    The chosen arm represents visually grounded answering.
    The rejected arm represents a failure mode where retrieval dominates and the
    image is ignored.
    """

    prompt = format_visual_alignment_prompt(sample, retrieval.topk_docs)
    chosen = PreferenceArm(
        prompt=prompt,
        response=sample.answer,
    )
    rejected = PreferenceArm(
        prompt=prompt,
        response=(
            "The answer relies on retrieved evidence without sufficient support from the image."
        ),
    )
    return PreferenceRecord(
        sample_id=sample.sample_id,
        pair_type="visual_alignment",
        chosen=chosen,
        rejected=rejected,
        metadata={
            "retrieval_query_type": retrieval.query_type,
            "retrieval_stage": retrieval.retrieval_stage,
            "num_docs": len(retrieval.topk_docs),
        },
    )


def build_thought_guidance_pairs(thought_records: list[ThoughtRecord]) -> list[PreferenceRecord]:
    """Thought retrieval branch for selecting high-quality reasoning traces.

    Chosen: g_direct=1 and g_rag=1
    Rejected: anything else
    """

    grouped: dict[str, list[ThoughtRecord]] = defaultdict(list)
    for row in thought_records:
        grouped[row.sample_id].append(row)

    output: list[PreferenceRecord] = []
    for sample_id, rows in grouped.items():
        chosen_candidates = [row for row in rows if row.g_direct == 1 and row.g_rag == 1]
        rejected_candidates = [row for row in rows if not (row.g_direct == 1 and row.g_rag == 1)]
        if not chosen_candidates or not rejected_candidates:
            continue
        chosen_row = _sort_best_thoughts(chosen_candidates)[0]
        rejected_row = _sort_worst_thoughts(rejected_candidates)[0]
        output.append(
            PreferenceRecord(
                sample_id=sample_id,
                pair_type="thought_guidance",
                chosen=PreferenceArm(
                    prompt="Generate a reasoning trace that reveals the true medical knowledge need before retrieval.",
                    response=chosen_row.thought,
                ),
                rejected=PreferenceArm(
                    prompt="Generate a reasoning trace that reveals the true medical knowledge need before retrieval.",
                    response=rejected_row.thought,
                ),
                metadata={
                    "chosen_thought_id": chosen_row.thought_id,
                    "rejected_thought_id": rejected_row.thought_id,
                    "chosen_g_direct": chosen_row.g_direct,
                    "chosen_g_rag": chosen_row.g_rag,
                    "rejected_g_direct": rejected_row.g_direct,
                    "rejected_g_rag": rejected_row.g_rag,
                },
            )
        )
    return output


def build_retrieval_utility_pairs(thought_records: list[ThoughtRecord]) -> list[PreferenceRecord]:
    """Thought retrieval branch for teaching when retrieval truly helps.

    Chosen: g_direct=0 and g_rag=1
    Rejected: g_direct=0 and g_rag=0
    """

    grouped: dict[str, list[ThoughtRecord]] = defaultdict(list)
    for row in thought_records:
        grouped[row.sample_id].append(row)

    output: list[PreferenceRecord] = []
    for sample_id, rows in grouped.items():
        helpful = [row for row in rows if row.g_direct == 0 and row.g_rag == 1]
        unhelpful = [row for row in rows if row.g_direct == 0 and row.g_rag == 0]
        if not helpful or not unhelpful:
            continue
        chosen_row = _sort_best_thoughts(helpful)[0]
        rejected_row = _sort_worst_thoughts(unhelpful)[0]
        output.append(
            PreferenceRecord(
                sample_id=sample_id,
                pair_type="retrieval_utility",
                chosen=PreferenceArm(
                    prompt="When internal reasoning is insufficient, produce the answer that correctly benefits from retrieved evidence.",
                    response=chosen_row.rag_answer,
                ),
                rejected=PreferenceArm(
                    prompt="When internal reasoning is insufficient, produce the answer that correctly benefits from retrieved evidence.",
                    response=rejected_row.rag_answer,
                ),
                metadata={
                    "chosen_thought_id": chosen_row.thought_id,
                    "rejected_thought_id": rejected_row.thought_id,
                    "chosen_doc_count": len(chosen_row.retrieved_docs),
                    "rejected_doc_count": len(rejected_row.retrieved_docs),
                },
            )
        )
    return output


def _sort_best_thoughts(rows: list[ThoughtRecord]) -> list[ThoughtRecord]:
    return sorted(
        rows,
        key=lambda row: (
            row.g_rag,
            row.g_direct,
            len(row.retrieved_docs),
            -len(row.thought),
        ),
        reverse=True,
    )


def _sort_worst_thoughts(rows: list[ThoughtRecord]) -> list[ThoughtRecord]:
    return sorted(
        rows,
        key=lambda row: (
            row.g_rag,
            row.g_direct,
            len(row.retrieved_docs),
            len(row.thought),
        ),
    )
