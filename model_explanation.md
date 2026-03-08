# `BiEncoderModel` Full Matrix Walkthrough (Text + Labels)

This file explains `encode`, `forward`, `compute_loss`, and `forward_predict` using concrete matrices for both text and labels.

The real model uses hidden size `768`, but the numeric matrix examples below use `D=4` so you can read every number.

## Setup for This Example

- `B=2` texts in a batch
- `max_num_labels=5`
- toy hidden size `D=4` (only for explanation)

Texts:

1. `T1 = "George Bush is American president"`
2. `T2 = "Roman Empire influenced modern law"`

Candidate labels per text:

1. `L1 = ["Politics", "History", "War", "Music"]`
2. `L2 = ["History", "Politics", "Biology"]`

So:

- label counts = `[4, 3]`
- total flattened labels = `7`

Targets (for training with negatives):

1. `T1 targets = [1, 1, 1, 0]`
2. `T2 targets = [1, 0, 0]`

---

## 1) `encode(texts_or_labels)` for Texts

Call:

```python
text_embeddings = encode([T1, T2])
```

### 1.1 Tokenizer output

Assume longest tokenized text length in this call is `L_text=6`.

`input_ids_text` shape `[2,6]`:

```text
[
  [101, 11, 12, 13, 14, 102],   # T1
  [101, 21, 22, 23, 102,   0]   # T2 + pad
]
```

`attention_mask_text` shape `[2,6]`:

```text
[
  [1, 1, 1, 1, 1, 1],
  [1, 1, 1, 1, 1, 0]
]
```

### 1.2 Encoder output

`last_hidden_state_text` shape `[2,6,4]`.

For T1 (`[6,4]`):

```text
[
  [ 0.2,  0.1,  0.5, -0.3],
  [ 0.0,  0.4,  0.1,  0.2],
  [ 0.3, -0.2,  0.7,  0.0],
  [ 0.1,  0.0, -0.1,  0.3],
  [ 0.5,  0.2,  0.4,  0.1],
  [ 0.2, -0.1,  0.0,  0.2]
]
```

For T2 (`[6,4]`):

```text
[
  [ 0.4,  0.2, -0.1,  0.3],
  [ 0.1,  0.5,  0.2, -0.2],
  [ 0.2,  0.0,  0.3,  0.4],
  [ 0.3, -0.3,  0.1,  0.1],
  [ 0.0,  0.1,  0.2,  0.2],
  [ 0.6,  0.6,  0.6,  0.6]   # padded token embedding (will be masked out)
]
```

### 1.3 Masked mean pooling

Expand mask to `[2,6,1]`, multiply elementwise, sum over token axis, then divide by valid token count.

For T1 valid count = 6:

```text
sum_T1 = [1.3, 0.4, 1.6, 0.5]
mean_T1 = [0.2167, 0.0667, 0.2667, 0.0833]
```

For T2 valid count = 5 (last token is pad):

```text
sum_T2 = [1.0, 0.5, 0.7, 0.8]
mean_T2 = [0.2, 0.1, 0.14, 0.16]
```

So output:

`text_embeddings` shape `[2,4]`:

```text
[
  [0.2167, 0.0667, 0.2667, 0.0833],   # embedding for T1
  [0.2,    0.1,    0.14,   0.16  ]    # embedding for T2
]
```

---

## 2) `encode(texts_or_labels)` for Labels

In `forward`, labels are flattened first:

```text
all_labels = [
  "Politics", "History", "War", "Music",   # from T1
  "History", "Politics", "Biology"         # from T2
]
```

Call:

```python
label_embeddings = encode(all_labels)
```

### 2.1 Tokenizer output for labels

Assume longest label token length is `L_label=3`.

`input_ids_label` shape `[7,3]` (toy IDs):

```text
[
  [101, 501, 102],   # Politics
  [101, 502, 102],   # History
  [101, 503, 102],   # War
  [101, 504, 102],   # Music
  [101, 502, 102],   # History
  [101, 501, 102],   # Politics
  [101, 505, 102]    # Biology
]
```

`attention_mask_label` shape `[7,3]`:

```text
[
  [1,1,1],
  [1,1,1],
  [1,1,1],
  [1,1,1],
  [1,1,1],
  [1,1,1],
  [1,1,1]
]
```

### 2.2 Encoder output and pooling for labels

`last_hidden_state_label` shape `[7,3,4]`, pooled to `[7,4]`.

Assume pooled vectors become:

```text
label_embeddings =
[
  [ 0.6,  0.1,  0.2,  0.0],   # Politics (for T1)
  [ 0.4,  0.5,  0.1, -0.1],   # History  (for T1)
  [ 0.7, -0.2,  0.3,  0.2],   # War      (for T1)
  [-0.3,  0.2,  0.0,  0.6],   # Music    (for T1)
  [ 0.4,  0.5,  0.1, -0.1],   # History  (for T2)
  [ 0.6,  0.1,  0.2,  0.0],   # Politics (for T2)
  [-0.2,  0.4,  0.5,  0.1]    # Biology  (for T2)
]
```

---

## 3) `forward(texts, batch_labels)`

### 3.1 Rebuild per-sample label structure with padding

`padded_label_embeddings` shape `[B,max_num_labels,D] = [2,5,4]`:

Sample 1 (4 real labels + 1 pad row):

```text
[
  [ 0.6,  0.1,  0.2,  0.0],   # Politics
  [ 0.4,  0.5,  0.1, -0.1],   # History
  [ 0.7, -0.2,  0.3,  0.2],   # War
  [-0.3,  0.2,  0.0,  0.6],   # Music
  [ 0.0,  0.0,  0.0,  0.0]    # pad
]
```

Sample 2 (3 real labels + 2 pad rows):

```text
[
  [ 0.4,  0.5,  0.1, -0.1],   # History
  [ 0.6,  0.1,  0.2,  0.0],   # Politics
  [-0.2,  0.4,  0.5,  0.1],   # Biology
  [ 0.0,  0.0,  0.0,  0.0],   # pad
  [ 0.0,  0.0,  0.0,  0.0]    # pad
]
```

`mask` shape `[2,5]`:

```text
[
  [1,1,1,1,0],
  [1,1,1,0,0]
]
```

### 3.2 Batch matrix multiply (`bmm`)

`text_embeddings` was:

```text
[
  [0.2167, 0.0667, 0.2667, 0.0833],   # T1
  [0.2,    0.1,    0.14,   0.16  ]    # T2
]
```

Unsqueeze:

- `text_embeddings.unsqueeze(2)` shape `[2,4,1]`

Now:

- `torch.bmm(padded_label_embeddings, text_embeddings.unsqueeze(2))`
- `[2,5,4] x [2,4,1] -> [2,5,1]`
- squeeze -> `[2,5]`

Raw dot-product scores (toy values):

```text
scores_raw =
[
  [ 0.1934, 0.1134, 0.2434, 0.0083, 0.0000],   # T1 vs its 5 slots
  [ 0.1040, 0.1580, 0.0920, 0.0000, 0.0000]    # T2 vs its 5 slots
]
```

After sigmoid:

```text
scores =
[
  [0.5482, 0.5283, 0.5606, 0.5021, 0.5000],
  [0.5260, 0.5394, 0.5230, 0.5000, 0.5000]
]
```

`forward` returns:

- `scores` `[2,5]`
- `mask` `[2,5]`

---

## 4) `compute_loss(scores, mask, targets)`

Suppose padded `targets` are:

```text
targets =
[
  [1,1,1,0,0],   # T1 (Music is negative)
  [1,0,0,0,0]    # T2 (Politics/Biology negative)
]
```

Use `mask` to keep only real label slots:

```text
mask =
[
  [1,1,1,1,0],
  [1,1,1,0,0]
]
```

Selected vectors:

```text
real_scores  = [0.5482, 0.5283, 0.5606, 0.5021, 0.5260, 0.5394, 0.5230]
real_targets = [1,      1,      1,      0,      1,      0,      0     ]
```

Then:

```python
loss = F.binary_cross_entropy(real_scores, real_targets)
```

This teaches:

- positives -> score up toward 1
- negatives -> score down toward 0

---

## 5) `forward_predict(texts, labels)`

`forward_predict` does:

1. call `forward(texts, labels)` to get `scores, mask`
2. for each text, map each valid label to its score
3. return JSON-like list

Example output:

```json
[
  {
    "text": "George Bush is American president",
    "scores": {
      "Politics": 0.55,
      "History": 0.53,
      "War": 0.56,
      "Music": 0.50
    }
  },
  {
    "text": "Roman Empire influenced modern law",
    "scores": {
      "History": 0.53,
      "Politics": 0.54,
      "Biology": 0.52
    }
  }
]
```

---

## 6) Direct Answer to Your Shape Question

For one text, yes:

- tokenizer -> `[1, L]`
- encoder -> `[1, L, 768]`
- pooled -> `[1, 768]`

For two labels:

- tokenizer -> `[2, L_label]`
- encoder -> `[2, L_label, 768]`
- pooled -> `[2, 768]`

So your core understanding is correct. The key correction is `L` is dynamic, not always 512 unless you force `max_length=512`.
