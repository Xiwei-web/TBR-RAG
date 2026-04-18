from __future__ import annotations

import argparse
import json

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from tbr_rag.data.dpo_dataset import DPOTorchDataset
from tbr_rag.train.dpo_utils import compute_dpo_loss, compute_sequence_logps
from tbr_rag.train.trainer_utils import build_llava_med_from_configs, ensure_output_dir, maybe_attach_lora
from tbr_rag.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Custom multimodal DPO training for TBR-RAG.")
    parser.add_argument("--paths", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dpo", required=True)
    args = parser.parse_args()

    paths_cfg = load_yaml(args.paths)
    dpo_cfg = load_yaml(args.dpo)
    dpo_path = paths_cfg["data"]["dpo_export"]
    output_dir = ensure_output_dir(dpo_cfg["training"]["output_dir"])

    policy_model = build_llava_med_from_configs(args.model)
    policy_model = maybe_attach_lora(policy_model, dpo_cfg)
    ref_model = build_llava_med_from_configs(args.model)
    ref_model.model.eval()
    for param in ref_model.model.parameters():
        param.requires_grad_(False)

    dataset = DPOTorchDataset(dpo_path)
    dataloader = DataLoader(
        dataset,
        batch_size=int(dpo_cfg["training"]["per_device_train_batch_size"]),
        shuffle=True,
        collate_fn=lambda rows: rows,
    )

    optimizer = AdamW(
        [param for param in policy_model.model.parameters() if param.requires_grad],
        lr=float(dpo_cfg["training"]["learning_rate"]),
        weight_decay=float(dpo_cfg["training"].get("weight_decay", 0.0)),
    )

    beta = float(dpo_cfg["training"].get("beta", 0.1))
    max_length = int(dpo_cfg["training"]["max_length"])
    grad_accum_steps = int(dpo_cfg["training"]["gradient_accumulation_steps"])
    num_epochs = int(dpo_cfg["training"]["num_train_epochs"])
    history: list[dict] = []
    global_step = 0

    policy_model.model.train()
    for epoch in range(num_epochs):
        progress = tqdm(dataloader, desc=f"DPO epoch {epoch + 1}/{num_epochs}")
        optimizer.zero_grad(set_to_none=True)
        for step, rows in enumerate(progress, start=1):
            prompts = [row["prompt"] for row in rows]
            image_paths = [row["image_path"] for row in rows]
            chosen_responses = [row["chosen"] for row in rows]
            rejected_responses = [row["rejected"] for row in rows]

            chosen_batch = policy_model.prepare_supervised_batch(image_paths, prompts, chosen_responses, max_length)
            rejected_batch = policy_model.prepare_supervised_batch(image_paths, prompts, rejected_responses, max_length)

            with torch.no_grad():
                ref_chosen_batch = ref_model.prepare_supervised_batch(image_paths, prompts, chosen_responses, max_length)
                ref_rejected_batch = ref_model.prepare_supervised_batch(image_paths, prompts, rejected_responses, max_length)

            policy_chosen_outputs = policy_model.model(
                input_ids=chosen_batch["input_ids"],
                attention_mask=chosen_batch["attention_mask"],
                pixel_values=chosen_batch.get("pixel_values"),
            )
            policy_rejected_outputs = policy_model.model(
                input_ids=rejected_batch["input_ids"],
                attention_mask=rejected_batch["attention_mask"],
                pixel_values=rejected_batch.get("pixel_values"),
            )

            with torch.no_grad():
                ref_chosen_outputs = ref_model.model(
                    input_ids=ref_chosen_batch["input_ids"],
                    attention_mask=ref_chosen_batch["attention_mask"],
                    pixel_values=ref_chosen_batch.get("pixel_values"),
                )
                ref_rejected_outputs = ref_model.model(
                    input_ids=ref_rejected_batch["input_ids"],
                    attention_mask=ref_rejected_batch["attention_mask"],
                    pixel_values=ref_rejected_batch.get("pixel_values"),
                )

            metrics = compute_dpo_loss(
                policy_chosen_logps=compute_sequence_logps(policy_chosen_outputs.logits, chosen_batch["labels"]),
                policy_rejected_logps=compute_sequence_logps(policy_rejected_outputs.logits, rejected_batch["labels"]),
                ref_chosen_logps=compute_sequence_logps(ref_chosen_outputs.logits, ref_chosen_batch["labels"]),
                ref_rejected_logps=compute_sequence_logps(ref_rejected_outputs.logits, ref_rejected_batch["labels"]),
                beta=beta,
            )

            loss = metrics.loss / grad_accum_steps
            loss.backward()

            if step % grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            progress.set_postfix(loss=float(metrics.loss.detach().cpu()), margin=metrics.reward_margin_mean)
            history.append(
                {
                    "epoch": epoch + 1,
                    "step": step,
                    "global_step": global_step,
                    "loss": float(metrics.loss.detach().cpu()),
                    "chosen_reward_mean": metrics.chosen_reward_mean,
                    "rejected_reward_mean": metrics.rejected_reward_mean,
                    "reward_margin_mean": metrics.reward_margin_mean,
                }
            )

        if len(dataloader) % grad_accum_steps != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        save_every_epoch = int(dpo_cfg["training"].get("save_every_epoch", 1))
        if (epoch + 1) % save_every_epoch == 0:
            epoch_dir = output_dir / f"epoch_{epoch + 1}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            policy_model.model.save_pretrained(epoch_dir)
            if policy_model.processor is not None:
                policy_model.processor.save_pretrained(epoch_dir)

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    policy_model.model.save_pretrained(final_dir)
    if policy_model.processor is not None:
        policy_model.processor.save_pretrained(final_dir)
    with (output_dir / "training_history.json").open("w", encoding="utf-8") as fh:
        json.dump(history, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
