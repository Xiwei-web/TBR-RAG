from __future__ import annotations

from dataclasses import dataclass

from tbr_rag.data.schemas import MedicalSample


@dataclass(slots=True)
class ThoughtCandidate:
    thought_id: str
    thought: str


class ThoughtSampler:
    """Placeholder thought sampler.

    Replace this class with model-backed generation when integrating the actual
    Med-LVLM backbone. The interface remains stable so later upgrades do not
    affect downstream pair construction code.
    """

    def __init__(self, num_samples: int) -> None:
        self.num_samples = num_samples

    def sample(self, sample: MedicalSample) -> list[ThoughtCandidate]:
        base = (
            f"Analyze the medical image carefully. Identify salient findings related "
            f"to the question: {sample.question}. Consider domain-specific evidence "
            f"for {sample.domain}."
        )
        thoughts = []
        for idx in range(self.num_samples):
            thoughts.append(
                ThoughtCandidate(
                    thought_id=f"{sample.sample_id}_t{idx}",
                    thought=f"{base} Candidate reasoning path {idx + 1}.",
                )
            )
        return thoughts
