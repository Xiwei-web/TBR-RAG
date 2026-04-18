from __future__ import annotations

import argparse

from tbr_rag.data.io import load_samples
from tbr_rag.utils.config import load_yaml
from tbr_rag.utils.jsonl import dump_jsonl, load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Export mixed preference pairs into DPO JSONL.")
    parser.add_argument("--paths", required=True)
    args = parser.parse_args()

    paths_cfg = load_yaml(args.paths)
    sample_map = {sample.sample_id: sample for sample in load_samples(paths_cfg["data"]["train_samples"])}
    rows = []
    for record in load_jsonl(paths_cfg["data"]["mixed_pairs"]):
        sample = sample_map[record["sample_id"]]
        rows.append(
            {
                "image_path": sample.image_path,
                "prompt": record["chosen"]["prompt"],
                "chosen": record["chosen"]["response"],
                "rejected": record["rejected"]["response"],
                "pair_type": record["pair_type"],
                "sample_id": record["sample_id"],
                "task": sample.task,
                "domain": sample.domain,
                "metadata": record.get("metadata", {}),
            }
        )
    dump_jsonl(paths_cfg["data"]["dpo_export"], rows)


if __name__ == "__main__":
    main()
