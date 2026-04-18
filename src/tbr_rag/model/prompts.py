from __future__ import annotations

from typing import Iterable

from tbr_rag.data.schemas import MedicalSample, RetrievedDocument


def format_thought_prompt(sample: MedicalSample, instruction: str) -> str:
    return (
        "You are a medical vision-language assistant.\n"
        f"Task: {sample.task}\n"
        f"Domain: {sample.domain}\n"
        f"Question: {sample.question}\n"
        f"Instruction: {instruction}\n"
        "Please reason step by step to identify the latent medical concepts that matter.\n"
    )


def format_direct_answer_prompt(sample: MedicalSample, thought: str) -> str:
    return (
        "You are answering a medical question grounded in the input image.\n"
        f"Question: {sample.question}\n"
        f"Reasoning trace: {thought}\n"
        "Give the answer directly and concisely.\n"
        "The answer is:"
    )


def format_rag_answer_prompt(
    sample: MedicalSample,
    thought: str,
    retrieved_docs: Iterable[RetrievedDocument],
) -> str:
    docs_text = "\n\n".join(
        f"[Doc {idx + 1}] {doc.text}" for idx, doc in enumerate(retrieved_docs)
    )
    return (
        "You are answering a medical question with both an image and retrieved medical evidence.\n"
        f"Question: {sample.question}\n"
        f"Reasoning trace: {thought}\n"
        f"Retrieved evidence:\n{docs_text}\n"
        "Use the image as primary grounding and the retrieved documents as supporting evidence.\n"
        "The answer is:"
    )


def format_visual_alignment_prompt(sample: MedicalSample, retrieved_docs: Iterable[RetrievedDocument]) -> str:
    docs_text = "\n\n".join(
        f"[Doc {idx + 1}] {doc.text}" for idx, doc in enumerate(retrieved_docs)
    )
    return (
        "You are answering a medical question with retrieved evidence.\n"
        f"Question: {sample.question}\n"
        f"Retrieved evidence:\n{docs_text}\n"
        "Answer using the actual medical image as the primary source of truth.\n"
    )


def format_vqa_inference_prompt(sample: MedicalSample, retrieved_docs: Iterable[RetrievedDocument] | None = None) -> str:
    if not retrieved_docs:
        return (
            "You are a medical vision-language assistant.\n"
            f"Question: {sample.question}\n"
            "Answer concisely.\n"
        )
    docs_text = "\n\n".join(
        f"[Doc {idx + 1}] {doc.text}" for idx, doc in enumerate(retrieved_docs)
    )
    return (
        "You are a medical vision-language assistant.\n"
        f"Question: {sample.question}\n"
        f"Retrieved evidence:\n{docs_text}\n"
        "Ground the answer in the image first and use retrieval as support.\n"
    )


def format_report_prompt(sample: MedicalSample, retrieved_docs: Iterable[RetrievedDocument] | None = None) -> str:
    base = (
        "You are a medical vision-language assistant.\n"
        "Generate a medical report grounded in the image.\n"
    )
    if not retrieved_docs:
        return base
    docs_text = "\n\n".join(
        f"[Doc {idx + 1}] {doc.text}" for idx, doc in enumerate(retrieved_docs)
    )
    return base + f"Retrieved evidence:\n{docs_text}\n"
