import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))

from karma.model import FullKARMAModel, KarmaCollator, KarmaDataset
from karma.utils import binary_entropy, compute_classification_metrics, read_jsonl


def area_under_risk_coverage(risks: np.ndarray, coverages: np.ndarray) -> float:
    if len(risks) == 0:
        return float("nan")
    order = np.argsort(coverages)
    return float(np.trapz(risks[order], coverages[order]))


def compute_risk_curve(df: pd.DataFrame, selector_col: str, num_points: int = 50) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["threshold", "coverage", "risk"])
    values = df[selector_col].to_numpy()
    thresholds = np.quantile(values, np.linspace(0.0, 1.0, num_points))
    rows = []
    for threshold in thresholds:
        mask = values <= threshold
        if not mask.any():
            continue
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": float(mask.mean()),
                "risk": float(df.loc[mask, "is_error"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selector", type=str, default="reliability")
    args = parser.parse_args()

    with (args.model_dir / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    rows = read_jsonl(args.manifest)
    dataset = KarmaDataset(rows, tokenizer, int(config["max_length"]))
    loader = DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 8)),
        shuffle=False,
        collate_fn=KarmaCollator(tokenizer),
    )

    model = FullKARMAModel(
        config["model_name"],
        use_uniform_regime=bool(config.get("use_uniform_regime", False)),
        disable_evidence_head=bool(config.get("disable_evidence_head", False)),
        disable_reliability_head=bool(config.get("disable_reliability_head", False)),
    )
    model.load_state_dict(torch.load(args.model_dir / "best_model.pt", map_location="cpu"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    outputs = []
    with torch.no_grad():
        for batch in loader:
            result = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            probs = result["veracity_prob"].cpu().numpy()
            rel = result["reliability_prob"].cpu().numpy()
            regime_prob = result["regime_probs"].cpu().numpy()
            for idx, uid in enumerate(batch["uids"]):
                row = rows[len(outputs)]
                outputs.append(
                    {
                        "uid": uid,
                        "label": int(batch["labels"][idx].item()),
                        "p_fake": float(probs[idx]),
                        "pred": int(probs[idx] >= 0.5),
                        "reliability": float(rel[idx]),
                        "selector_reliability": float(rel[idx]),
                        "selector_msp": float(max(probs[idx], 1.0 - probs[idx])),
                        "selector_entropy": float(binary_entropy(np.asarray([probs[idx]])).item()),
                        "regime_id": int(batch["regime_id"][idx].item()),
                        "regime_name": row.get("regime_name", ""),
                        "ke_bin": row.get("ke_bin", ""),
                        "source": row.get("source", ""),
                        "regime_entropy": float(
                            -(regime_prob[idx] * np.log(np.clip(regime_prob[idx], 1e-6, 1.0))).sum()
                        ),
                    }
                )

    df = pd.DataFrame(outputs)
    df["is_error"] = (df["pred"] != df["label"]).astype(int)
    probs = df["p_fake"].to_numpy()
    labels = df["label"].to_numpy()
    metrics = compute_classification_metrics(labels, probs)

    selector_col = args.selector if args.selector.startswith("selector_") else f"selector_{args.selector}"
    risk_curve = compute_risk_curve(df, selector_col)
    metrics["aurc"] = area_under_risk_coverage(risk_curve["risk"].to_numpy(), risk_curve["coverage"].to_numpy())
    confident = df[(df["p_fake"] >= 0.8) | (df["p_fake"] <= 0.2)]
    metrics["hc_error"] = float(confident["is_error"].mean()) if not confident.empty else float("nan")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_dir / "predictions.csv", index=False)
    risk_curve.to_csv(args.output_dir / f"risk_coverage_{args.selector}.csv", index=False)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    if "ke_bin" in df.columns:
        df.groupby("ke_bin").agg({"p_fake": "mean", "is_error": "mean", "uid": "count"}).reset_index().to_csv(
            args.output_dir / "by_ke.csv",
            index=False,
        )
    df.groupby("regime_id").agg({"p_fake": "mean", "is_error": "mean", "uid": "count"}).reset_index().to_csv(
        args.output_dir / "by_regime.csv",
        index=False,
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
