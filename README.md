# KARMA

Minimal review release for the core KARMA training and evaluation path.

This repository only contains the model code and CLI entrypoints. Data, checkpoints, logs, figures, and the full preprocessing pipeline are intentionally excluded.

## Layout

```text
KARMA/
├── karma/
├── scripts/
├── configs/
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python scripts/train.py \
  --train-manifest path/to/train.jsonl \
  --output-dir runs/karma_full \
  --model-name microsoft/deberta-v3-base
```

The training manifest must already include `error_label`.

## Evaluate

```bash
python scripts/eval.py \
  --model-dir runs/karma_full \
  --manifest path/to/test.jsonl \
  --output-dir outputs/post2023_eval \
  --selector reliability
```

## Minimal JSONL fields

Training:

```json
{
  "uid": "sample-1",
  "base_uid": "claim-1",
  "text": "Example article text.",
  "label": 1,
  "regime_id": 0,
  "evidence_score": 0.42,
  "error_label": 0
}
```

Evaluation:

```json
{
  "uid": "sample-2",
  "text": "Example article text.",
  "label": 0,
  "regime_id": 2,
  "evidence_score": 0.31,
  "ke_bin": "K_Mid",
  "source": "post2023"
}
```

`regime_name` can be included when available. See `configs/full_karma_deberta.json` for the default training values used in this release.
