# Full Pipeline Walkthrough

This traces the entire project in the order you actually run it, step by step.

---

## Stage 1: Generate Synthetic Data (`scripts/llm/llm.py`)

**You run:** `python scripts/llm/llm.py`

This is the very first step — you need training data before anything else.

### What it does

1. Connects to the Cerebras API (an LLM inference provider)
2. In a loop of 100 batches (1000 samples / 10 per batch):
   - Picks a random topic (e.g., "Travel") and sub-topic (e.g., "Restaurants")
   - Asks the LLM: "Generate 10 diverse text classification examples about Travel"
   - The LLM returns structured JSON thanks to the Pydantic schema (`schema.py`)
   - Saves progress to `data/synthetic_data.json` after each batch

### The prompt (`prompt.py`)

```python
random_picker(topics, sub_topic)
# Returns: topic="Travel", sub="Restaurants", num_label=3

create_prompt(few_shot_examples, num_examples=10)
# Builds: "Generate 10 examples about Travel (sub-topic: Restaurants).
#          Each text should have exactly 3 labels from: [Finance, Economy, Biology, ...]
#          Here are some examples: ..."
```

The few-shot examples (`few_shot_examples.py`) show the LLM the format:
```python
[
  {"text": "The stock market crashed yesterday.", "labels": ["Finance", "Economy"]},
  {"text": "A new species of bird was discovered...", "labels": ["Biology", "Environment", "Animals"]}
]
```

### Output: `data/synthetic_data.json`

~1000 examples, each with a text and its ground-truth labels:

```json
[
  {
    "text": "The boutique hostel in Lisbon now offers guests free upcycled clothing...",
    "labels": ["Travel", "Fashion", "Environment", "Business"]
  },
  {
    "text": "A recent study measured the carbon footprint of tourists' wardrobes...",
    "labels": ["Travel", "Environment", "Science", "Business"]
  }
]
```

These labels are **positive** (correct) labels. The model will also need **negative** (wrong) labels during training — that happens in Stage 2.

---

## Stage 2: Train the Model (`scripts/train.py`)

**You run:** `uv run python scripts/train.py`

This is the main training script. Let's trace through it line by line.

### 2.1 Load Config (`train.py:112-129`)

```python
config = _load_config(ROOT / "config.yaml")
```

Reads `config.yaml`:
```yaml
model:
  name: "bert-base-uncased"       # which pretrained BERT to use
  max_num_labels: 5               # max labels per sample (for padding)

training:
  num_steps: 1000                 # how many gradient updates
  batch_size: 8                   # samples per batch
  learning_rate: 2e-5             # how fast to adjust weights
  optimizer: "adamw"              # optimizer type

data:
  synthetic_data_path: "data/synthetic_data.json"
```

### 2.2 Load Data and Create Dataset (`train.py:131-134`)

```python
with open(data_path) as f:
    data = json.load(f)    # load all 1000 examples from JSON

# max_num_negatives comes from config: training_cfg.get("max_num_negatives", 10)
# config.yaml doesn't define it, so it uses the default value 10
dataset = TextLabelDataset(data, max_num_negatives=max_num_negatives)
```

This calls `dataset.py`. Here's what happens:

#### Inside `TextLabelDataset.__init__` (`dataset.py:16-19`)

```python
self.samples = data                    # store all 1000 examples
self.max_num_negatives = max_num_negatives  # from config (default 10)
self.all_labels = sorted({lab for s in data for lab in s["labels"]})
# Collects every unique label across ALL examples:
# → ["Animals", "Art", "Biology", "Business", ..., "Travel"]  (20 unique labels)
```

This `all_labels` list is the pool from which we'll randomly pick wrong labels later.

### 2.3 Create DataLoader (`train.py:135-140`)

```python
dataloader = DataLoader(
    dataset,
    batch_size=batch_size,       # from config.yaml → training.batch_size (8)
    shuffle=True,
    collate_fn=lambda b: collate_fn(b, max_num_labels=max_num_labels),
    # max_num_labels comes from config.yaml → model.max_num_labels (5)
)
```

The DataLoader does two things:
1. **Shuffle** the 1000 examples randomly
2. **Group** them into batches (batch_size from config, default 8)

For each batch of 8, it calls `__getitem__` 8 times, then passes the 8 results to `collate_fn`.

#### What happens in each `__getitem__` call (`dataset.py:24-35`)

Say the DataLoader picks sample idx=0:

```python
text = "The boutique hostel in Lisbon..."
positive_labels = ["Travel", "Fashion", "Environment", "Business"]
```

**Step A — Negative Sampling** (`dataset.py:5-12`):

The model needs to see wrong labels too, otherwise it only learns to score everything high.

```python
# Remove positives from the pool of 20 labels:
pool = ["Animals", "Art", "Biology", "Economy", "Education", "Entertainment",
        "Finance", "Food", "Health", "History", "Literature", "Music",
        "Politics", "Science", "Sports", "Technology"]
# 16 labels remaining

# Pick random count k between 1 and min(10, 16) → say k=3
# Randomly sample 3:
negative_labels = ["Sports", "Health", "Music"]
```

**Step B — Combine into one list:**

```python
candidate_labels = ["Travel", "Fashion", "Environment", "Business", "Sports", "Health", "Music"]
targets          = [   1,        1,           1,            1,          0,        0,       0    ]
#                    ^^^^ positives (correct) ^^^^          ^^^^^^ negatives (wrong) ^^^^^^
```

**Returns:** `("The boutique hostel...", candidate_labels, targets)`

#### What `collate_fn` does with 8 items (`train.py:40-72`)

Each of the 8 items has a different number of labels (positives + negatives vary).
Tensors need uniform shapes, so we pad to `max_num_labels=5`.

Concrete example with batch_size=2 for simplicity:

```
Item 0: ("Hostel text...", ["Travel","Fashion","Environment","Sports","Health"], [1,1,1,0,0])
Item 1: ("Carbon text...", ["Travel","Science","Music"],                         [1,1,0])
```

Item 0 has 5 labels (no padding needed), Item 1 has 3 labels (pad 2 zeros):

```python
# Output dict:
{
  "texts":        ["Hostel text...", "Carbon text..."],

  "batch_labels": [["Travel","Fashion","Environment","Sports","Health"],
                   ["Travel","Science","Music"]],          # ragged list, NOT padded

  "targets": tensor([[1., 1., 1., 0., 0.],                # [2, 5] padded with 0s
                      [1., 1., 0., 0., 0.]]),

  "mask":    tensor([[True, True, True, True, True],       # [2, 5] padded with False
                      [True, True, True, False, False]])
}
```

The `mask` tells later code: "only True positions are real labels — ignore False positions."

### 2.4 Create Model and Optimizer (`train.py:142-144`)

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model_name and max_num_labels both come from config.yaml:
#   model_name     = model_cfg.get("name", "bert-base-uncased")       → "bert-base-uncased"
#   max_num_labels = int(model_cfg.get("max_num_labels", 5))          → 5
model = BiEncoderModel(model_name=model_name, max_num_labels=max_num_labels).to(device)

optimizer = _build_optimizer(model, training_cfg)
# _build_optimizer reads from config.yaml:
#   training_cfg.get("optimizer", "adamw")      → "adamw"
#   training_cfg.get("learning_rate", 2e-5)     → 2e-5
# Then returns: torch.optim.AdamW(model.parameters(), lr=2e-5)
# The "adamw" and 2e-5 are defaults only if config.yaml doesn't specify them.
```

This calls `model.py`:

#### Inside `BiEncoderModel.__init__` (`model.py:12-17`)

```python
# model_name is passed in from config.yaml (e.g., "bert-base-uncased")
self.shared_encoder = AutoModel.from_pretrained(model_name)
# Downloads and loads the pretrained BERT model (~110M parameters)
# BERT takes token IDs in, outputs 768-dim vectors for each token

self.tokenizer = AutoTokenizer.from_pretrained(model_name)
# The tokenizer converts text strings → token IDs that BERT understands
# e.g., "Travel" → [101, 4440, 102]

self.max_num_labels = max_num_labels   # from config.yaml → model.max_num_labels
```

Key: there's ONE shared encoder used for BOTH texts and labels. That's the "Bi" in BiEncoder — two paths (text path and label path), same BERT.

### 2.5 Training Loop (`train.py:146-156`)

```python
# num_steps comes from config.yaml → training.num_steps (1000)
step = 0
while step < num_steps:
    for batch in dataloader:        # each batch = 8 samples with negatives + padding
        step += 1
        loss = train_step(model, batch, optimizer, device)

        if step % 10 == 0 or step == 1:
            print(f"step={step}/{num_steps} loss={loss:.4f}")

        if step >= num_steps:
            break
```

Each iteration of the loop does one complete gradient update. Let's trace `train_step`:

#### Inside `train_step` (`train.py:75-94`)

```python
def train_step(model, batch, optimizer, device):
    model.train()                          # enable training mode (dropout, etc.)

    targets = batch["targets"].to(device)  # [8, 5] → move to GPU if available
    batch_mask = batch["mask"].to(device)  # [8, 5]

    optimizer.zero_grad(set_to_none=True)  # clear old gradients

    scores, model_mask = model(batch["texts"], batch["batch_labels"])    # ← FORWARD PASS
    effective_mask = batch_mask & model_mask                             # combine both masks
    loss = model.compute_loss(scores, effective_mask, targets)           # ← LOSS
    loss.backward()                                                      # ← BACKPROP
    optimizer.step()                                                     # ← UPDATE WEIGHTS

    return float(loss.item())
```

Now let's go deep into the forward pass:

#### Inside `model.forward()` (`model.py:34-75`)

**Step 1 — Flatten all labels:**

```python
# batch_labels = [["Travel","Fashion","Environment","Sports","Health"],
#                 ["Travel","Science","Music"]]

all_labels = ["Travel","Fashion","Environment","Sports","Health","Travel","Science","Music"]
# 8 labels total (flattened into one list)
```

**Step 2 — Encode labels** via `encode()` (`model.py:19-32`):

```python
label_embeddings = self.encode(all_labels)
```

Inside `encode()`:
```
self.tokenizer(all_labels)
  → input_ids:      [8, L_label]      (L_label = max token length across 8 labels)
  → attention_mask:  [8, L_label]

self.shared_encoder(input_ids, attention_mask)
  → last_hidden_state: [8, L_label, 768]    (768-dim vector for EACH token)
```

But we need ONE vector per label, not one per token. So we do **mean pooling**:

```python
att_mask = attention_mask.unsqueeze(-1)        # [8, L_label, 1]
pooled = (last_hidden_state * att_mask).sum(1) / att_mask.sum(1)
# Multiply: zero out padding tokens
# Sum over tokens: [8, 768]
# Divide by count of real tokens: [8, 768]

# Result: label_embeddings [8, 768]
# Each label is now a single 768-dim vector
```

**Step 3 — Encode texts** (same process):

```python
text_embeddings = self.encode(texts)    # [2, 768]
```

**Step 4 — Rebuild per-sample structure with padding** (`model.py:48-66`):

The flat `label_embeddings [8, 768]` needs to be split back per sample
and padded to `[B, max_num_labels, D] = [2, 5, 768]`:

```
label_counts = [5, 3]    (Item 0 had 5 labels, Item 1 had 3)

padded_label_embeddings = zeros(2, 5, 768)

Sample 0: copy label_embeddings[0:5] → padded[0, 0:5, :]     # all 5 slots filled
Sample 1: copy label_embeddings[5:8] → padded[1, 0:3, :]     # slots 3,4 stay zeros

model_mask:
  [True,  True,  True,  True,  True ]     # sample 0: all 5 real
  [True,  True,  True,  False, False]     # sample 1: 3 real, 2 padding
```

**Step 5 — Dot product similarity** (`model.py:72`):

```python
scores = torch.bmm(padded_label_embeddings, text_embeddings.unsqueeze(2)).squeeze(2)
# [2, 5, 768] × [2, 768, 1] → [2, 5, 1] → squeeze → [2, 5]
```

What this computes for each (text, label) pair:
```
score = sum(text_embed[i] × label_embed[i] for i in range(768))
```
If text and label embeddings point in the same direction → high score.
If they point in different directions → low score.

**Step 6 — Sigmoid** (`model.py:73`):

```python
scores = torch.sigmoid(scores)    # squash raw dot products to [0, 1]
```

```
Before sigmoid: [2.3, 1.8, -1.5, 0.1, 0.0]   ← any real number
After sigmoid:  [0.91, 0.86, 0.18, 0.52, 0.50] ← probability-like [0, 1]
```

**Returns:** `(scores [2,5], model_mask [2,5])`

#### Back in `train_step` — Loss Computation (`model.py:77-89`)

```python
effective_mask = batch_mask & model_mask
# AND the two masks — keeps only positions that are real in BOTH

loss = model.compute_loss(scores, effective_mask, targets)
```

Inside `compute_loss`:

```python
real_label_scores = scores[effective_mask]      # flatten to only real positions
real_targets = targets[effective_mask]

# Example:
# real_scores  = [0.55, 0.53, 0.56, 0.50, 0.52,  0.53, 0.54, 0.48]  (8 values: 5+3)
# real_targets = [  1,    1,    1,    0,    0,       1,    1,    0  ]

loss = F.binary_cross_entropy(real_scores, real_targets)
```

BCE per label (each is independent):
```
Travel  (target=1, score=0.55): -log(0.55)     = 0.598   "push higher"
Fashion (target=1, score=0.53): -log(0.53)     = 0.635   "push higher"
Environ (target=1, score=0.56): -log(0.56)     = 0.580   "push higher"
Sports  (target=0, score=0.50): -log(1-0.50)   = 0.693   "push lower"
Health  (target=0, score=0.52): -log(1-0.52)   = 0.734   "push lower"
Travel  (target=1, score=0.53): -log(0.53)     = 0.635   "push higher"
Science (target=1, score=0.54): -log(0.54)     = 0.616   "push higher"
Music   (target=0, score=0.48): -log(1-0.48)   = 0.654   "push lower"

Average = (0.598 + 0.635 + 0.580 + 0.693 + 0.734 + 0.635 + 0.616 + 0.654) / 8
        = 0.643
```

#### Back in `train_step` — Backprop and Update

```python
loss.backward()     # compute gradient of loss w.r.t. every BERT weight
optimizer.step()    # nudge each weight in the direction that reduces loss
```

The gradient flows backwards through:
```
loss (scalar 0.643)
  ↓ backward through BCE
sigmoid outputs
  ↓ backward through sigmoid
raw dot product scores
  ↓ backward through bmm
text_embeddings + label_embeddings
  ↓ backward through mean pooling
BERT last_hidden_state
  ↓ backward through all 12 BERT transformer layers
token embeddings (the actual weights being updated)
```

After this one step, the BERT weights are slightly adjusted so that:
- "Travel" embedding moves **closer** to travel text embeddings → score goes up
- "Sports" embedding moves **away** from travel text embeddings → score goes down

Repeat 1000 times. Each time with different random negatives.

### 2.6 Save Trained Model (`train.py:158-160`)

```python
output_dir.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(output_dir))
```

Inside `save_pretrained` (`model.py:110-118`):

```python
self.shared_encoder.save_pretrained(save_dir)    # saves model.safetensors (BERT weights)
self.tokenizer.save_pretrained(save_dir)         # saves tokenizer.json + tokenizer_config.json
# saves bi_encoder_config.json with {"max_num_labels": self.max_num_labels}
# (the value that was loaded from config.yaml)
```

This creates `artifacts/bi_encoder_model/` with:
```
artifacts/bi_encoder_model/
├── model.safetensors          ← fine-tuned BERT weights
├── config.json                ← BERT architecture config (hidden_size, num_layers, etc.)
├── tokenizer.json             ← tokenizer vocabulary and rules
├── tokenizer_config.json      ← tokenizer settings
└── bi_encoder_config.json     ← our custom config: {"max_num_labels": 5}
```

---

## Stage 3: Run Inference (`main.py`)

**You run:** `uv run python main.py --sentence "The stock market crashed" --labels Finance Sports Health`

### 3.1 Parse Arguments (`main.py:8-29`)

```python
args.model_path = "artifacts/bi_encoder_model"
args.sentence = "The stock market crashed"
args.labels = ["Finance", "Sports", "Health"]
```

### 3.2 Load Trained Model (`main.py:36-42`)

```python
model = BiEncoderModel.from_pretrained("artifacts/bi_encoder_model")
```

Inside `from_pretrained` (`model.py:126-138`):

```python
# Read bi_encoder_config.json → {"max_num_labels": 5}
# Then call: BiEncoderModel("artifacts/bi_encoder_model", 5)
#   → AutoModel.from_pretrained("artifacts/bi_encoder_model")   ← loads fine-tuned BERT
#   → AutoTokenizer.from_pretrained("artifacts/bi_encoder_model") ← loads tokenizer
```

Now you have the trained model with weights that were adjusted during 1000 training steps.

### 3.3 Predict (`main.py:44-51`)

```python
model.eval()     # disable dropout, batch norm — we're not training

texts = ["The stock market crashed"]
batch_labels = [["Finance", "Sports", "Health"]]
output = model.forward_predict(texts, batch_labels)
```

Inside `forward_predict` (`model.py:91-107`):

```python
@torch.no_grad()     # don't track gradients — saves memory, faster
def forward_predict(self, texts, labels):
    scores, mask = self.forward(texts, labels)
    # This runs the EXACT same forward pass as during training:
    #   encode labels → encode text → dot product → sigmoid
    # But with trained weights, the scores are now meaningful

    # Build result dict for each text:
    results = []
    for i, text in enumerate(texts):
        text_result = {}
        for j, label in enumerate(labels[i]):
            if j < self.max_num_labels and mask[i, j]:
                text_result[label] = float(f"{scores[i, j].item():.2f}")
        results.append({"text": text, "scores": text_result})
    return results
```

### 3.4 Output

```json
[
  {
    "text": "The stock market crashed",
    "scores": {
      "Finance": 0.89,
      "Sports": 0.12,
      "Health": 0.15
    }
  }
]
```

After training, the model learned that "Finance" is semantically close to stock market text,
while "Sports" and "Health" are far away. That's zero-shot classification — the model never
saw these exact texts during training, but it learned the general relationship between topics
and text content.

---

## Complete Execution Order Summary

```
1. python scripts/llm/llm.py
   └── Generates data/synthetic_data.json (1000 labeled examples)

2. python scripts/train.py
   ├── Loads config.yaml
   ├── Loads synthetic_data.json
   ├── Creates TextLabelDataset (adds negative sampling)
   ├── Creates DataLoader (batching + collation with padding)
   ├── Creates BiEncoderModel (loads pretrained BERT)
   ├── Training loop × 1000 steps:
   │   ├── DataLoader.__next__()
   │   │   ├── dataset.__getitem__() × 8 (each adds random negatives)
   │   │   └── collate_fn() (pads to max_num_labels=5)
   │   └── train_step()
   │       ├── model.forward()
   │       │   ├── encode(all_labels)   → [N, 768]
   │       │   ├── encode(texts)        → [B, 768]
   │       │   ├── pad + restructure    → [B, 5, 768]
   │       │   ├── bmm (dot product)    → [B, 5]
   │       │   └── sigmoid              → [B, 5] scores in [0,1]
   │       ├── compute_loss(scores, mask, targets) → scalar BCE loss
   │       ├── loss.backward()          → compute gradients
   │       └── optimizer.step()         → update BERT weights
   └── model.save_pretrained("artifacts/bi_encoder_model/")

3. python main.py --sentence "..." --labels Finance Sports Health
   ├── BiEncoderModel.from_pretrained("artifacts/bi_encoder_model/")
   ├── model.forward_predict(texts, labels)
   │   └── model.forward() (same as training, but no gradients)
   └── Print JSON output with label scores
```

---

## Data Shape at Every Step

```
synthetic_data.json:
  1000 items, each {"text": str, "labels": [str, ...]}

dataset.__getitem__(idx):
  → (text: str,
     candidate_labels: [str × N],     ← N = positives + negatives (varies 2-14)
     targets: [int × N])              ← 1 for positive, 0 for negative

collate_fn(batch of 8):
  → texts:        [str × 8]
  → batch_labels: [list[str] × 8]          (ragged, each ≤ 5)
  → targets:      FloatTensor [8, 5]       (padded with 0)
  → mask:         BoolTensor  [8, 5]       (padded with False)

model.encode(all_labels):
  tokenizer   → input_ids [N_total, L_label]
  BERT        → last_hidden_state [N_total, L_label, 768]
  mean pool   → [N_total, 768]

model.encode(texts):
  tokenizer   → input_ids [8, L_text]
  BERT        → last_hidden_state [8, L_text, 768]
  mean pool   → [8, 768]

model.forward:
  padded_label_embeddings → [8, 5, 768]
  bmm                     → [8, 5]
  sigmoid                 → [8, 5]     (scores)
  mask                    → [8, 5]     (bool)

compute_loss:
  scores[mask]  → [num_real_labels]     (e.g., 35 values if avg 4.4 labels × 8)
  targets[mask] → [num_real_labels]
  BCE           → scalar loss
```
