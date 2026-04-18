from __future__ import annotations

import argparse

from tbr_rag.data.io import (
    load_samples,
    save_mixed_summary,
    save_preference_records,
    save_retrieval_records,
    save_thought_records,
)
from tbr_rag.model.llava_med import LlavaMedInterface, LlavaMedRuntimeConfig
from tbr_rag.preference.builders import (
    build_retrieval_utility_pairs,
    build_thought_guidance_pairs,
    build_visual_alignment_pair,
)
from tbr_rag.preference.mixer import PreferenceMixConfig, PreferenceMixer
from tbr_rag.retriever.simple import CorpusDocument, SimpleDomainAwareRetriever
from tbr_rag.thought.generator import ThoughtGenerationConfig, ThoughtGenerator
from tbr_rag.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Construct TBR-RAG preference pairs.")
    parser.add_argument("--paths", required=True)
    parser.add_argument("--retrieval", required=True)
    parser.add_argument("--thought", required=True)
    parser.add_argument("--model", required=False)
    args = parser.parse_args()

    paths_cfg = load_yaml(args.paths)
    retrieval_cfg = load_yaml(args.retrieval)
    thought_cfg = load_yaml(args.thought)

    samples = load_samples(paths_cfg["data"]["train_samples"])
    retriever = SimpleDomainAwareRetriever(_build_corpus(samples))
    top_k = int(retrieval_cfg["retrieval"]["top_k"])

    visual_retrieval_records = [retriever.retrieve_by_image(sample, top_k=top_k) for sample in samples]
    visual_pairs = [
        build_visual_alignment_pair(sample, retrieval)
        for sample, retrieval in zip(samples, visual_retrieval_records)
    ]

    thought_records = []
    if args.model:
        model_cfg = load_yaml(args.model)
        model = LlavaMedInterface(LlavaMedRuntimeConfig(**model_cfg["model"])).load_base_model()
        generator = ThoughtGenerator(
            model=model,
            retriever=retriever,
            config=ThoughtGenerationConfig(
                num_samples=int(thought_cfg["thought"]["num_samples"]),
                thought_instruction=thought_cfg["thought"]["direct_prompt"],
                sampling_temperature=float(thought_cfg["thought"].get("sampling_temperature", 0.2)),
                sampling_top_p=float(thought_cfg["thought"].get("sampling_top_p", 0.9)),
                max_new_tokens=int(thought_cfg["thought"].get("max_new_tokens", 256)),
            ),
        )
        for sample in samples:
            thought_records.extend(generator.generate_records(sample, top_k=top_k))

    thought_pairs = build_thought_guidance_pairs(thought_records)
    utility_pairs = build_retrieval_utility_pairs(thought_records)

    mixer = PreferenceMixer(
        PreferenceMixConfig(
            strategy=paths_cfg["mixing"]["strategy"],
            seed=int(paths_cfg["mixing"]["seed"]),
            visual_alignment_weight=int(paths_cfg["mixing"]["visual_alignment_weight"]),
            thought_guidance_weight=int(paths_cfg["mixing"]["thought_guidance_weight"]),
            retrieval_utility_weight=int(paths_cfg["mixing"]["retrieval_utility_weight"]),
        )
    )
    mixed_pairs, summary = mixer.mix(visual_pairs, thought_pairs, utility_pairs)

    save_retrieval_records(paths_cfg["data"]["visual_retrieval_records"], visual_retrieval_records)
    save_thought_records(paths_cfg["data"]["thought_records"], thought_records)
    save_preference_records(paths_cfg["data"]["visual_pairs"], visual_pairs)
    save_preference_records(paths_cfg["data"]["thought_pairs"], thought_pairs)
    save_preference_records(paths_cfg["data"]["utility_pairs"], utility_pairs)
    save_preference_records(paths_cfg["data"]["mixed_pairs"], mixed_pairs)
    save_mixed_summary(paths_cfg["data"]["mixed_summary"], summary)


def _build_corpus(samples):
    return [
        CorpusDocument(
            doc_id=f"doc_{sample.sample_id}",
            text=sample.report or sample.answer or sample.question,
            domain=sample.domain,
            image_path=sample.image_path,
            source_dataset=sample.metadata.get("dataset"),
        )
        for sample in samples
    ]


if __name__ == "__main__":
    main()
