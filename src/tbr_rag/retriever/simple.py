from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tbr_rag.data.schemas import MedicalSample, RetrievedDocument
from tbr_rag.retriever.base import BaseRetriever, make_retrieval_record


@dataclass(slots=True)
class CorpusDocument:
    doc_id: str
    text: str
    domain: str | None = None
    image_path: str | None = None
    source_dataset: str | None = None


class SimpleDomainAwareRetriever(BaseRetriever):
    """A replaceable retriever implementation with explicit two-query behavior.

    The retrieval logic here is intentionally lightweight, but the code path now
    matches TBR-RAG more closely:
    - visual alignment pairs call `retrieve_by_image`
    - thought-guided pairs call `retrieve_by_thought`
    """

    def __init__(self, corpus: list[CorpusDocument]) -> None:
        self.corpus = corpus

    def retrieve_by_image(self, sample: MedicalSample, top_k: int):
        query = f"{sample.domain} {Path(sample.image_path).name} {sample.question}"
        docs = self._rank_documents(query=query, domain=sample.domain, top_k=top_k)
        return make_retrieval_record(
            sample_id=sample.sample_id,
            query_type="image",
            query_text=None,
            topk_docs=docs,
            retrieval_stage="visual_alignment",
            metadata={"query_proxy": query},
        )

    def retrieve_by_thought(self, sample: MedicalSample, thought: str, top_k: int):
        docs = self._rank_documents(query=thought, domain=sample.domain, top_k=top_k)
        return make_retrieval_record(
            sample_id=sample.sample_id,
            query_type="thought",
            query_text=thought,
            topk_docs=docs,
            retrieval_stage="thought_guided",
            metadata={"thought_length": len(thought.split())},
        )

    def _rank_documents(self, query: str, domain: str, top_k: int) -> list[RetrievedDocument]:
        query_tokens = {token.lower() for token in query.split() if token.strip()}
        scored: list[tuple[float, CorpusDocument]] = []
        for doc in self.corpus:
            doc_tokens = {token.lower() for token in doc.text.split() if token.strip()}
            overlap = len(query_tokens & doc_tokens)
            domain_bonus = 1000.0 if doc.domain == domain else 0.0
            score = domain_bonus + float(overlap)
            scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            RetrievedDocument(
                doc_id=doc.doc_id,
                text=doc.text,
                score=score,
                image_path=doc.image_path,
                source_dataset=doc.source_dataset,
            )
            for score, doc in scored[:top_k]
        ]
