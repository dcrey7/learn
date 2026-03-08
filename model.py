import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModel, AutoTokenizer


class BiEncoderModel(nn.Module):
    def __init__(self, model_name, max_num_labels):
        super(BiEncoderModel, self).__init__()
        # Shared encoder for both text and labels
        self.shared_encoder = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_num_labels = max_num_labels  # Maximum labels per sample

    def encode(self, texts_or_labels):
        """
        Encodes a list of texts or labels using the shared encoder.
        """
        inputs = self.tokenizer(texts_or_labels, return_tensors="pt", padding=True, truncation=True)
        device = next(self.shared_encoder.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        outputs = self.shared_encoder(**inputs)
        # mask-aware mean pooling
        # last_hidden_state: [B, seq_len, D]
        att_mask = inputs["attention_mask"].unsqueeze(-1).to(outputs.last_hidden_state.dtype)
        pooled = (outputs.last_hidden_state * att_mask).sum(1) / att_mask.sum(1).clamp(min=1e-6)
        return pooled

    def forward(self, texts, batch_labels):
        """
        texts: List of input texts with batch size B
        batch_labels: List of lists containing labels for each text
        """
        B = len(texts)

        # Flatten all labels in the batch
        all_labels = [label for labels in batch_labels for label in labels]
        label_embeddings = self.encode(all_labels)  # Shape: [Num_labels_in_batch, D]

        # Encode texts
        text_embeddings = self.encode(texts)  # Shape: [B, D]

        # Prepare to recover batch structure
        label_counts = [len(labels) for labels in batch_labels]
        max_num_label = self.max_num_labels
        device = text_embeddings.device

        padded_label_embeddings = torch.zeros(
            B, max_num_label, label_embeddings.size(-1), device=device
        )
        mask = torch.zeros(B, max_num_label, dtype=torch.bool, device=device)

        current = 0
        for i, count in enumerate(label_counts):
            usable_count = min(count, max_num_label)
            if usable_count > 0:
                padded_label_embeddings[i, :usable_count, :] = label_embeddings[
                    current : current + usable_count
                ]
                mask[i, :usable_count] = 1
            current += count

        # Compute similarity scores between text and each label
        # text_embeddings: [B, D]
        # padded_label_embeddings: [B, max_num_label, D]
        # scores: [B, max_num_label]
        scores = torch.bmm(padded_label_embeddings, text_embeddings.unsqueeze(2)).squeeze(2)
        scores = torch.sigmoid(scores)

        return scores, mask

    def compute_loss(self, scores, mask, targets):
        """
        Compute binary cross-entropy on valid (non-padding) label positions.
        """
        targets = targets.to(scores.device).float()
        real_label_scores = scores[mask]
        real_targets = targets[mask]

        if real_label_scores.numel() == 0:
            return torch.tensor(0.0, device=scores.device, requires_grad=True)

        loss = F.binary_cross_entropy(real_label_scores, real_targets)
        return loss

    @torch.no_grad()
    def forward_predict(self, texts, labels):
        """
        texts: List of input texts
        labels: List of labels corresponding to the texts
        Returns:
            List of JSON objects with label scores for each text
        """
        scores, mask = self.forward(texts, labels)
        results = []
        for i, text in enumerate(texts):
            text_result = {}
            for j, label in enumerate(labels[i]):
                if j < self.max_num_labels and mask[i, j]:
                    text_result[label] = float(f"{scores[i, j].item():.2f}")
            results.append({"text": text, "scores": text_result})
        return results

    # HF methods
    def save_pretrained(self, save_dir):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        self.shared_encoder.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)

        with open(save_dir / "bi_encoder_config.json", "w", encoding="utf-8") as f:
            json.dump({"max_num_labels": self.max_num_labels}, f, indent=2)

    def push_to_hub(self, repo_id, save_dir, private=True):
        self.save_pretrained(save_dir)
        api = HfApi()
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        api.upload_folder(folder_path=save_dir, repo_id=repo_id)

    @classmethod
    def from_pretrained(cls, model_name):
        local_cfg = Path(model_name) / "bi_encoder_config.json"

        if local_cfg.exists():
            with open(local_cfg, "r", encoding="utf-8") as f:
                config = json.load(f)
        else:
            downloaded_cfg = hf_hub_download(repo_id=model_name, filename="bi_encoder_config.json")
            with open(downloaded_cfg, "r", encoding="utf-8") as f:
                config = json.load(f)

        return cls(model_name, config["max_num_labels"])


# Example Usage
if __name__ == "__main__":
    model_name = "bert-base-uncased"
    max_num_labels = 5
    model = BiEncoderModel(model_name, max_num_labels)

    texts = ["I love machine learning.", "Deep learning models are powerful."]
    batch_labels = [
        ["AI", "Machine Learning"],
        ["Deep Learning", "Neural Networks", "AI"],
    ]

    # Forward pass
    scores, mask = model(texts, batch_labels)
    print("Scores:", scores)
    print("Mask:", mask)

    # Prediction with JSON output
    predictions = model.forward_predict(texts, batch_labels)
    print("Predictions:", predictions)
