import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))

from karma.model import FullKARMAModel, KarmaCollator, KarmaDataset, compute_triplet_loss
from karma.utils import compute_classification_metrics, read_jsonl, set_seed


def evaluate(model, loader, device: str):
    model.eval()
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            all_labels.append(batch["labels"].numpy())
            all_probs.append(outputs["veracity_prob"].cpu().numpy())
    return compute_classification_metrics(np.concatenate(all_labels), np.concatenate(all_probs))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lambda-reg", type=float, default=0.5)
    parser.add_argument("--lambda-evd", type=float, default=0.3)
    parser.add_argument("--lambda-rel", type=float, default=1.0)
    parser.add_argument("--lambda-ctr", type=float, default=0.2)
    parser.add_argument("--lambda-cal", type=float, default=0.1)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--use-uniform-regime", action="store_true")
    parser.add_argument("--disable-evidence-head", action="store_true")
    parser.add_argument("--disable-reliability-head", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows = read_jsonl(args.train_manifest)
    if not train_rows:
        raise ValueError("Empty train manifest.")
    if "error_label" not in train_rows[0]:
        raise ValueError("Train manifest must contain error_label.")

    if args.max_train_samples and args.max_train_samples < len(train_rows):
        sampled = pd.DataFrame(train_rows)
        sampled, _ = train_test_split(
            sampled,
            train_size=args.max_train_samples,
            random_state=args.seed,
            stratify=sampled["label"],
        )
        train_rows = sampled.to_dict(orient="records")

    if args.val_manifest and args.val_manifest.exists():
        val_rows = read_jsonl(args.val_manifest)
    else:
        train_rows, val_rows = train_test_split(
            train_rows,
            test_size=0.1,
            random_state=args.seed,
            stratify=[row["label"] for row in train_rows],
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collator = KarmaCollator(tokenizer)
    train_loader = DataLoader(
        KarmaDataset(train_rows, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        KarmaDataset(val_rows, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    model = FullKARMAModel(
        args.model_name,
        use_uniform_regime=args.use_uniform_regime,
        disable_evidence_head=args.disable_evidence_head,
        disable_reliability_head=args.disable_reliability_head,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_score = float("-inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        running = []
        for batch in train_loader:
            labels = batch["labels"].to(device)
            regime_id = batch["regime_id"].to(device)
            evidence_score = batch["evidence_score"].to(device)
            error_label = batch["error_label"].to(device)
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            loss_cls = F.binary_cross_entropy_with_logits(outputs["veracity_logits"], labels)
            loss_reg = F.cross_entropy(outputs["regime_logits"], regime_id)
            loss_evd = F.mse_loss(outputs["evidence_pred"], evidence_score)
            loss_rel = F.binary_cross_entropy_with_logits(outputs["reliability_logits"], error_label)
            loss_ctr = compute_triplet_loss(outputs["pooled"], labels.long(), regime_id, batch["base_uids"])
            brier = torch.mean((outputs["veracity_prob"] - labels) ** 2)
            loss = (
                loss_cls
                + args.lambda_reg * loss_reg
                + args.lambda_evd * loss_evd
                + args.lambda_rel * loss_rel
                + args.lambda_ctr * loss_ctr
                + args.lambda_cal * brier
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running.append(float(loss.item()))

        val_metrics = evaluate(model, val_loader, device)
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(running)), **val_metrics})
        with (args.output_dir / "history.json").open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "train_loss": float(np.mean(running)),
                    "val_auroc": val_metrics["auroc"],
                    "val_f1": val_metrics["f1"],
                    "val_ece": val_metrics["ece"],
                }
            ),
            flush=True,
        )
        current_score = val_metrics["auroc"]
        if math.isnan(current_score):
            current_score = val_metrics["f1"]
        if epoch == 0 or current_score > best_score:
            best_score = current_score
            torch.save(model.state_dict(), args.output_dir / "best_model.pt")

    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2, default=str)
    print(json.dumps({"best_val_score": best_score, "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
