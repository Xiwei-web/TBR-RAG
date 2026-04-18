from __future__ import annotations

from abc import ABC, abstractmethod

from tbr_rag.data.schemas import MedicalSample, RetrievalRecord, RetrievedDocument


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve_by_image(self, sample: MedicalSample, top_k: int) -> RetrievalRecord:
        raise NotImplementedError

    @abstractmethod
    def retrieve_by_thought(self, sample: MedicalSample, thought: str, top_k: int) -> RetrievalRecord:
        raise NotImplementedError


def make_retrieval_record(
    sample_id: str,
    query_type: str,
    query_text: str | None,
    topk_docs: list[RetrievedDocument],
    retrieval_stage: str,
    metadata: dict | None = None,
) -> RetrievalRecord:
    return RetrievalRecord(
        sample_id=sample_id,
        query_type=query_type,
        query_text=query_text,
        topk_docs=topk_docs,
        retrieval_stage=retrieval_stage,
        metadata=metadata or {},
    )
