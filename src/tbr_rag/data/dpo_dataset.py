from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset

from tbr_rag.utils.jsonl import load_jsonl


@dataclass(slots=True)
class DPOExample:
    image_path: str | None
    prompt: str
    chosen: str
    rejected: str
    pair_type: str
    sample_id: str
    metadata: dict[str, Any]


def load_dpo_examples(path: str) -> list[DPOExample]:
    return [DPOExample(**row) for row in load_jsonl(path)]


def load_dpo_dataset(path: str) -> Dataset:
    rows = list(load_jsonl(path))
    if not rows:
        return Dataset.from_list([])
    return Dataset.from_list(rows)


class DPOTorchDataset(TorchDataset):
    def __init__(self, path: str) -> None:
        self.rows = list(load_jsonl(path))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]
