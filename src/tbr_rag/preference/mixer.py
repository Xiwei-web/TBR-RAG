from __future__ import annotations

import random
from dataclasses import dataclass

from tbr_rag.data.schemas import MixedPreferenceSummary, PreferenceRecord


@dataclass(slots=True)
class PreferenceMixConfig:
    strategy: str = "round_robin"
    seed: int = 42
    visual_alignment_weight: int = 1
    thought_guidance_weight: int = 1
    retrieval_utility_weight: int = 1


class PreferenceMixer:
    def __init__(self, config: PreferenceMixConfig) -> None:
        self.config = config
        self._rng = random.Random(config.seed)

    def mix(
        self,
        visual_alignment_pairs: list[PreferenceRecord],
        thought_guidance_pairs: list[PreferenceRecord],
        retrieval_utility_pairs: list[PreferenceRecord],
    ) -> tuple[list[PreferenceRecord], MixedPreferenceSummary]:
        if self.config.strategy == "round_robin":
            mixed = self._round_robin_mix(
                visual_alignment_pairs,
                thought_guidance_pairs,
                retrieval_utility_pairs,
            )
        elif self.config.strategy == "weighted_shuffle":
            mixed = self._weighted_shuffle_mix(
                visual_alignment_pairs,
                thought_guidance_pairs,
                retrieval_utility_pairs,
            )
        else:
            raise ValueError(f"Unsupported mixing strategy: {self.config.strategy}")

        summary = MixedPreferenceSummary(
            num_visual_alignment_pairs=len(visual_alignment_pairs),
            num_thought_guidance_pairs=len(thought_guidance_pairs),
            num_retrieval_utility_pairs=len(retrieval_utility_pairs),
            num_total_pairs=len(mixed),
            mixing_strategy=self.config.strategy,
        )
        return mixed, summary

    def _round_robin_mix(
        self,
        visual_alignment_pairs: list[PreferenceRecord],
        thought_guidance_pairs: list[PreferenceRecord],
        retrieval_utility_pairs: list[PreferenceRecord],
    ) -> list[PreferenceRecord]:
        buckets = [
            list(visual_alignment_pairs),
            list(thought_guidance_pairs),
            list(retrieval_utility_pairs),
        ]
        output: list[PreferenceRecord] = []
        while any(buckets):
            for bucket in buckets:
                if bucket:
                    output.append(bucket.pop(0))
        return output

    def _weighted_shuffle_mix(
        self,
        visual_alignment_pairs: list[PreferenceRecord],
        thought_guidance_pairs: list[PreferenceRecord],
        retrieval_utility_pairs: list[PreferenceRecord],
    ) -> list[PreferenceRecord]:
        weighted: list[PreferenceRecord] = []
        weighted.extend(visual_alignment_pairs * self.config.visual_alignment_weight)
        weighted.extend(thought_guidance_pairs * self.config.thought_guidance_weight)
        weighted.extend(retrieval_utility_pairs * self.config.retrieval_utility_weight)
        self._rng.shuffle(weighted)
        return weighted
