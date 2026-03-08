"""Train BiEncoderModel on synthetic multi-label data.

Input data format (JSON list):
[
  {"text": "...", "labels": ["A", "B"]},
  ...
]

Dataset item format (from dataset.py):
    (text: str, candidate_labels: list[str], targets: list[int])

Collate output format:
    {
      "texts": list[str],
      "batch_labels": list[list[str]],
      "targets": FloatTensor[B, max_num_labels],
      "mask": BoolTensor[B, max_num_labels],
    }
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset import TextLabelDataset  # noqa: E402
from model import BiEncoderModel  # noqa: E402


def collate_fn(batch: list[tuple[str, list[str], list[int]]], max_num_labels: int) -> dict[str, Any]:
    """Pad/truncate variable label lists into fixed-size tensors.

    Working example:
        batch = [
            ("text A", ["Politics", "History", "Music"], [1, 1, 0]),
            ("text B", ["History", "Biology"], [1, 0]),
        ]
        max_num_labels = 5

        returns:
            texts = ["text A", "text B"]
            batch_labels = [["Politics", "History", "Music"], ["History", "Biology"]]
            targets = tensor([[1., 1., 0., 0., 0.], [1., 0., 0., 0., 0.]])
            mask = tensor([[True, True, True, False, False],
                           [True, True, False, False, False]])
    """
    output: dict[str, Any] = {"texts": [], "batch_labels": [], "targets": [], "mask": []}

    for text, candidate_labels, targets in batch:
        candidate_labels = candidate_labels[:max_num_labels]
        targets = targets[:max_num_labels]

        pad_len = max_num_labels - len(candidate_labels)

        output["texts"].append(text)
        output["batch_labels"].append(candidate_labels)
        output["targets"].append(targets + [0] * pad_len)
        output["mask"].append([True] * len(candidate_labels) + [False] * pad_len)

    output["targets"] = torch.tensor(output["targets"], dtype=torch.float32)
    output["mask"] = torch.tensor(output["mask"], dtype=torch.bool)
    return output


def train_step(
    model: torch.nn.Module,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one optimization step and return scalar loss."""
    model.train()

    targets = batch["targets"].to(device)
    batch_mask = batch["mask"].to(device)

    optimizer.zero_grad(set_to_none=True)
    scores, model_mask = model(batch["texts"], batch["batch_labels"])
    effective_mask = batch_mask & model_mask
    loss = model.compute_loss(scores, effective_mask, targets)
    loss.backward()
    optimizer.step()

    return float(loss.item())


def _load_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_optimizer(model: torch.nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    name = str(cfg.get("optimizer", "adamw")).lower()
    lr = float(cfg.get("learning_rate", 2e-5))

    if name != "adamw":
        raise ValueError(f"Unsupported optimizer '{name}'. Use 'adamw'.")

    return torch.optim.AdamW(model.parameters(), lr=lr)


if __name__ == "__main__":
    config = _load_config(ROOT / "config.yaml")

    model_cfg = config.get("model", {})
    training_cfg = config.get("training", {})
    data_cfg = config.get("data", {})

    model_name = model_cfg.get("name", "bert-base-uncased")
    max_num_labels = int(model_cfg.get("max_num_labels", 5))

    num_steps = int(training_cfg.get("num_steps", 1000))
    batch_size = int(training_cfg.get("batch_size", 8))
    max_num_negatives = int(training_cfg.get("max_num_negatives", 10))
    output_dir = Path(training_cfg.get("output_dir", ROOT / "artifacts" / "bi_encoder_model"))

    data_path = Path(data_cfg.get("synthetic_data_path", ROOT / "data" / "synthetic_data.json"))
    if not data_path.is_absolute():
        data_path = ROOT / data_path

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    dataset = TextLabelDataset(data, max_num_negatives=max_num_negatives)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, max_num_labels=max_num_labels),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiEncoderModel(model_name=model_name, max_num_labels=max_num_labels).to(device)
    optimizer = _build_optimizer(model, training_cfg)

    step = 0
    while step < num_steps:
        for batch in dataloader:
            step += 1
            loss = train_step(model, batch, optimizer, device)

            if step % 10 == 0 or step == 1:
                print(f"step={step}/{num_steps} loss={loss:.4f}")

            if step >= num_steps:
                break

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    print(f"Saved model to: {output_dir}")
