from __future__ import annotations

import argparse
import json
from pathlib import Path

from tbr_rag.data.io import load_samples, save_prediction_records
from tbr_rag.data.schemas import PredictionRecord
from tbr_rag.eval.metrics_report import compute_report_metrics
from tbr_rag.eval.metrics_vqa import compute_vqa_metrics
from tbr_rag.model.llava_med import LlavaMedInterface, LlavaMedRuntimeConfig
from tbr_rag.model.prompts import format_report_prompt, format_thought_prompt, format_vqa_inference_prompt
from tbr_rag.retriever.simple import CorpusDocument, SimpleDomainAwareRetriever
from tbr_rag.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TBR-RAG on VQA or report generation.")
    parser.add_argument("--paths", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval", required=True)
    args = parser.parse_args()

    paths_cfg = load_yaml(args.paths)
    model_cfg = load_yaml(args.model)
    eval_cfg = load_yaml(args.eval)

    split_path = paths_cfg["data"][eval_cfg["evaluation"]["samples_key"]]
    output_path = paths_cfg["outputs"]["eval_predictions"]
    metrics_path = paths_cfg["outputs"]["eval_metrics"]

    samples = load_samples(split_path)
    model = LlavaMedInterface(LlavaMedRuntimeConfig(**model_cfg["model"])).load_base_model()
    adapter_path = eval_cfg["evaluation"].get("adapter_path", "")
    if adapter_path:
        model.load_lora_checkpoint(adapter_path)

    retriever = SimpleDomainAwareRetriever(_build_corpus(samples))
    prediction_rows: list[PredictionRecord] = []
    predictions: list[str] = []
    references: list[str] = []

    top_k = int(eval_cfg["evaluation"].get("top_k", 0))
    use_retrieval = bool(eval_cfg["evaluation"].get("use_retrieval", False))
    retrieval_query_type = eval_cfg["evaluation"].get("retrieval_query_type", "image")

    for sample in samples:
        retrieved_docs = None
        if use_retrieval and top_k > 0:
            if retrieval_query_type == "image":
                retrieved_docs = retriever.retrieve_by_image(sample, top_k=top_k).topk_docs
            else:
                thought = model.generate(
                    image_path=sample.image_path,
                    prompt=format_thought_prompt(
                        sample,
                        eval_cfg["evaluation"].get(
                            "thought_instruction",
                            "Reason about the latent clinical concepts before retrieval.",
                        ),
                    ),
                    generation_kwargs={"temperature": 0.0, "do_sample": False, "max_new_tokens": 128},
                )
                retrieved_docs = retriever.retrieve_by_thought(sample, thought=thought, top_k=top_k).topk_docs

        prompt = (
            format_vqa_inference_prompt(sample, retrieved_docs)
            if sample.task == "vqa"
            else format_report_prompt(sample, retrieved_docs)
        )
        prediction = model.generate(
            image_path=sample.image_path,
            prompt=prompt,
            generation_kwargs=eval_cfg["evaluation"].get("generation_kwargs", {}),
        )
        reference = sample.answer if sample.task == "vqa" else (sample.report or "")
        prediction_rows.append(
            PredictionRecord(
                sample_id=sample.sample_id,
                task=sample.task,
                prediction=prediction,
                reference=reference,
                metadata={
                    "used_retrieval": use_retrieval,
                    "top_k": top_k,
                    "retrieval_query_type": retrieval_query_type,
                },
            )
        )
        predictions.append(prediction)
        references.append(reference)

    save_prediction_records(output_path, prediction_rows)
    metrics = (
        compute_vqa_metrics(predictions, references)
        if samples and samples[0].task == "vqa"
        else compute_report_metrics(predictions, references)
    )
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(metrics_path).open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)


def _build_corpus(samples):
    return [
        CorpusDocument(
            doc_id=f"corpus_{sample.sample_id}",
            text=sample.report or sample.answer or sample.question,
            domain=sample.domain,
            image_path=sample.image_path,
            source_dataset=sample.metadata.get("dataset"),
        )
        for sample in samples
    ]


if __name__ == "__main__":
    main()
