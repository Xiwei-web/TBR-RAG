from __future__ import annotations

from dataclasses import dataclass

from tbr_rag.data.schemas import MedicalSample, ThoughtRecord
from tbr_rag.model.llava_med import LlavaMedInterface
from tbr_rag.model.prompts import (
    format_direct_answer_prompt,
    format_rag_answer_prompt,
    format_thought_prompt,
)
from tbr_rag.retriever.base import BaseRetriever
from tbr_rag.thought.scorer import AnswerScorer


@dataclass(slots=True)
class ThoughtGenerationConfig:
    num_samples: int
    thought_instruction: str
    sampling_temperature: float = 0.2
    sampling_top_p: float = 0.9
    max_new_tokens: int = 256


class ThoughtGenerator:
    def __init__(
        self,
        model: LlavaMedInterface,
        retriever: BaseRetriever,
        config: ThoughtGenerationConfig,
    ) -> None:
        self.model = model
        self.retriever = retriever
        self.config = config

    def generate_records(self, sample: MedicalSample, top_k: int) -> list[ThoughtRecord]:
        rows: list[ThoughtRecord] = []
        for idx in range(self.config.num_samples):
            thought_prompt = format_thought_prompt(sample, self.config.thought_instruction)
            thought = self.model.generate(
                image_path=sample.image_path,
                prompt=thought_prompt,
                generation_kwargs={
                    "temperature": self.config.sampling_temperature,
                    "top_p": self.config.sampling_top_p,
                    "max_new_tokens": self.config.max_new_tokens,
                    "do_sample": True,
                },
            )
            retrieval = self.retriever.retrieve_by_thought(sample, thought=thought, top_k=top_k)
            direct_answer = self.model.generate(
                image_path=sample.image_path,
                prompt=format_direct_answer_prompt(sample, thought),
                generation_kwargs={"temperature": 0.0, "do_sample": False, "max_new_tokens": 128},
            )
            rag_answer = self.model.generate(
                image_path=sample.image_path,
                prompt=format_rag_answer_prompt(sample, thought, retrieval.topk_docs),
                generation_kwargs={"temperature": 0.0, "do_sample": False, "max_new_tokens": 128},
            )
            scored = AnswerScorer.score(sample, direct_answer=direct_answer, rag_answer=rag_answer)
            rows.append(
                ThoughtRecord(
                    sample_id=sample.sample_id,
                    thought_id=f"{sample.sample_id}_thought_{idx}",
                    thought=thought,
                    direct_answer=scored.direct_answer,
                    rag_answer=scored.rag_answer,
                    g_direct=scored.g_direct,
                    g_rag=scored.g_rag,
                    retrieved_docs=retrieval.topk_docs,
                    sampling_metadata={
                        "temperature": self.config.sampling_temperature,
                        "top_p": self.config.sampling_top_p,
                    },
                    answer_metadata={"retrieval_stage": retrieval.retrieval_stage},
                )
            )
        return rows
