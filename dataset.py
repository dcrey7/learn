import random
from torch.utils.data import Dataset as TorchDataset


def negative_sampling(batch_labels, all_labels, max_num_negatives=10):
    negative_samples = []
    for labels in batch_labels:
        pool = [l for l in all_labels if l not in labels]
        k = random.randint(1, min(max_num_negatives, len(pool))) if pool else 0
        neg = random.sample(pool, k) if k > 0 else []
        negative_samples.append(neg)
    return negative_samples


class TextLabelDataset(TorchDataset):
    def __init__(self, text_labels_inputs, max_num_negatives=10):
        self.samples = text_labels_inputs
        self.max_num_negatives = max_num_negatives
        self.all_labels = sorted({lab for s in text_labels_inputs for lab in s["labels"]})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text = self.samples[idx]["text"]
        positive_labels = self.samples[idx]["labels"]

        negative_labels = negative_sampling(
            [positive_labels], self.all_labels, self.max_num_negatives
        )[0]

        candidate_labels = positive_labels + negative_labels
        targets = [1] * len(positive_labels) + [0] * len(negative_labels)

        return text, candidate_labels, targets


# Backward-compatible alias for earlier imports.
TextlabelDataset = TextLabelDataset
