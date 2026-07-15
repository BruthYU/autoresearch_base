"""
Autoresearch contact-probe baseline.

Usage:
    python train.py
    python train.py --data-root protein_data/smoke --epochs 2

The fixed data/features/evaluation live in prepare.py. This file is intentionally
small and hackable: agents should mostly edit the constants and ContactProbe.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import (
    PRIMARY_METRIC,
    build_pair_dataset,
    iter_eval_samples,
    evaluate_prediction,
    list_available_layers,
    predict_contact_map_from_logits_model,
    resolve_data_root,
    summarize_eval_rows,
)


# ---------------------------------------------------------------------------
# Experiment knobs (agent-editable)
# ---------------------------------------------------------------------------

LAYER = 0                 # default to layer 0; must exist in protein_data
SEED = 42

EPOCHS = 200
BATCH_SIZE = 65536
LR = 1e-2
WEIGHT_DECAY = 1e-4

MINSEP = 3
NEG_PER_POS = 4
MAX_PAIRS_PER_PROTEIN = 250000
PREDICTION_CHUNK_SIZE = 262144

HIDDEN_DIM = 0            # 0 = linear probe; >0 = one hidden layer MLP
DROPOUT = 0.0
LOG_EVERY = 25

RESULTS_FIELDS = [
    "timestamp",
    "commit",
    "primary_metric",
    "layer",
    "output_dir",
    "status",
    "description",
    "peak_vram_mb",
    "train_loss",
    "total_seconds",
    "num_params",
]


# ---------------------------------------------------------------------------
# Model (agent-editable)
# ---------------------------------------------------------------------------


class ContactProbe(nn.Module):
    """Tiny logits model over per-pair attention-head features."""

    def __init__(self, n_features: int, hidden_dim: int = HIDDEN_DIM, dropout: float = DROPOUT):
        super().__init__()
        if hidden_dim <= 0:
            self.net = nn.Linear(n_features, 1)
        else:
            self.net = nn.Sequential(
                nn.LayerNorm(n_features),
                nn.Linear(n_features, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple contact probe on prepared ESMC features.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--layer", type=int, default=LAYER)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--results-tsv", type=Path, default=Path("results.tsv"))
    parser.add_argument("--status", default="pending", choices=["pending", "keep", "discard", "crash"])
    parser.add_argument("--description", default="")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def validate_layer(layer: int, data_root: Path) -> None:
    available = list_available_layers(data_root=data_root)
    if not available:
        raise RuntimeError(f"No prepared layer features found under {data_root}. Run prepare.py first.")
    if layer not in available:
        raise ValueError(f"Layer {layer} is not available. Valid choices: {available}")


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def make_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = Path("auto_records") / f"{timestamp}_outputs"
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def current_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def current_git_subject() -> str:
    try:
        return subprocess.check_output(
            ["git", "show", "-s", "--format=%s", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return ""


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def clean_tsv_value(value) -> str:
    return str(value).replace("\t", " ").replace("\n", " ")


def append_results_tsv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_FIELDS, delimiter="\t", extrasaction="ignore")
        if needs_header:
            writer.writeheader()
        writer.writerow({key: clean_tsv_value(row.get(key, "")) for key in RESULTS_FIELDS})


def save_figures(
    out_dir: Path,
    history: list[dict],
    eval_rows: list[dict],
    contact_maps: list[dict],
    layer: int,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[warn] matplotlib unavailable, skipping figures: {exc}", flush=True)
        return

    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    if history:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([row["epoch"] for row in history], [row["loss"] for row in history])
        ax.set_xlabel("epoch")
        ax.set_ylabel("train loss")
        ax.set_title("Contact probe training loss")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "train_loss.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    if eval_rows:
        names = [f"{row['pdb_id']}_{row['chain_id']}" for row in eval_rows]
        values = [float(row["long_P@L"]) for row in eval_rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(names, values)
        ax.set_xlabel("eval protein")
        ax.set_ylabel("long P@L")
        ax.set_title("Eval long-range contact precision")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "eval_long_p_at_l.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    if contact_maps:
        n = len(contact_maps)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
        fig.suptitle(f"Contact Probe: Layer {layer}", fontsize=14, fontweight="bold")
        for ax, item in zip(axes[0], contact_maps):
            predictions = item["predictions"]
            contacts = item["contacts"]
            seqlen = contacts.shape[0]
            relative_distance = np.add.outer(-np.arange(seqlen), np.arange(seqlen))
            bottom_mask = relative_distance < 0
            masked_image = np.ma.masked_where(bottom_mask, predictions)
            invalid_mask = np.abs(np.add.outer(np.arange(seqlen), -np.arange(seqlen))) < 6
            ranked = predictions.copy()
            ranked[invalid_mask] = float("-inf")
            topl_val = np.sort(ranked.reshape(-1))[-seqlen]
            pred_contacts = ranked >= topl_val
            true_positives = contacts & pred_contacts & ~bottom_mask
            false_positives = ~contacts & pred_contacts & ~bottom_mask
            other_contacts = contacts & ~pred_contacts & ~bottom_mask

            ax.imshow(masked_image, cmap="Blues")
            ax.plot(*np.where(other_contacts), "o", c="grey", ms=1)
            ax.plot(*np.where(false_positives), "o", c="r", ms=1)
            ax.plot(*np.where(true_positives), "o", c="b", ms=1)
            ax.set_title(f"{item['name']}: Long P@L {100 * item['long_p_at_l']:.1f}")
            ax.axis("square")
            ax.set_xlim([0, seqlen])
            ax.set_ylim([0, seqlen])
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(figures_dir / f"contact_maps_eval_layer_{layer:02d}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def evaluate_and_save_predictions(
    model: nn.Module,
    layer: int,
    data_root: Path,
    out_dir: Path,
) -> tuple[dict, list[dict], list[dict]]:
    prediction_dir = out_dir / "predictions" / "eval" / f"layer_{layer:02d}"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    eval_rows = []
    contact_maps = []
    for item in iter_eval_samples(layer=layer, split="eval", data_root=data_root):
        sample = item["sample"]
        predictions = predict_contact_map_from_logits_model(
            model=model,
            features=item["features"],
            chunk_size=PREDICTION_CHUNK_SIZE,
        )
        contacts = item["contacts"]
        metrics = evaluate_prediction(predictions, contacts)
        name = f"{sample.pdb_id}_{sample.chain_id}"
        np.save(prediction_dir / f"{name}.npy", predictions)
        eval_rows.append({
            "split": sample.split,
            "pdb_id": sample.pdb_id,
            "chain_id": sample.chain_id,
            "length": sample.length,
            "layer": int(layer),
            **metrics,
        })
        contact_maps.append({
            "name": name,
            "predictions": predictions,
            "contacts": contacts,
            "long_p_at_l": float(metrics["long_P@L"]),
        })
    return summarize_eval_rows(eval_rows), eval_rows, contact_maps


def train_one_epoch(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    device: torch.device,
) -> float:
    model.train()
    n = x.shape[0]
    order = torch.randperm(n)
    total_loss = 0.0
    total_seen = 0
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        xb = x[idx].to(device, non_blocking=True)
        yb = y[idx].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(idx)
        total_seen += len(idx)
    return total_loss / max(total_seen, 1)


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    t_start = time.time()
    set_seed(SEED)

    data_root = resolve_data_root(args.data_root)
    layer = int(args.layer)
    validate_layer(layer, data_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Data root: {data_root}")
    print(f"Available layers: {list_available_layers(data_root=data_root)}")
    print(f"Using layer: {layer}")
    print(f"Device: {device}")

    x, y = build_pair_dataset(
        layer=layer,
        seed=SEED,
        minsep=MINSEP,
        neg_per_pos=NEG_PER_POS,
        max_pairs_per_protein=MAX_PAIRS_PER_PROTEIN,
        data_root=data_root,
    )
    x = x.float()
    y = y.float()
    positives = int(y.sum().item())
    print(f"Training pairs: {len(y):,} | positives: {positives:,} | features: {x.shape[-1]}")
    out_dir = make_output_dir()
    timestamp = out_dir.name.removesuffix("_outputs")
    commit = current_git_commit()
    description = current_git_subject() or args.description or f"layer {layer} contact probe"
    print(f"Output dir: {out_dir.resolve()}")

    model = ContactProbe(x.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    smooth_loss = None
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, x, y, optimizer, BATCH_SIZE, device)
        smooth_loss = loss if smooth_loss is None else 0.9 * smooth_loss + 0.1 * loss
        history.append({"epoch": epoch, "loss": loss, "smooth_loss": smooth_loss})
        if epoch == 1 or epoch == args.epochs or epoch % LOG_EVERY == 0:
            print(f"epoch {epoch:04d}/{args.epochs} | loss: {loss:.6f} | smooth: {smooth_loss:.6f}", flush=True)
        if not math.isfinite(loss):
            print("FAIL")
            raise SystemExit(1)

    t_train = time.time()
    metrics, eval_rows, contact_maps = evaluate_and_save_predictions(model, layer, data_root, out_dir)
    t_end = time.time()

    peak_vram_mb = 0.0
    if torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

    summary = {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float, str))
    }
    summary.update({
        "timestamp": timestamp,
        "commit": commit,
        "status": args.status,
        "description": description,
        "train_loss": float(smooth_loss),
        "training_seconds": t_train - t_start,
        "total_seconds": t_end - t_start,
        "peak_vram_mb": peak_vram_mb,
        "num_params": num_params(model),
        "layer": layer,
        "data_root": str(data_root),
        "output_dir": str(out_dir.resolve()),
    })

    write_csv(out_dir / "train_loss.csv", history)
    write_csv(out_dir / "eval_metrics.csv", eval_rows)
    write_csv(out_dir / "summary.csv", [summary])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    save_figures(out_dir, history, eval_rows, contact_maps, layer)
    append_results_tsv(args.results_tsv, summary)

    print("---")
    print(f"primary_metric:   {summary['primary_metric']:.6f}")
    print(f"{PRIMARY_METRIC}: {summary.get(PRIMARY_METRIC, float('nan')):.6f}")
    print(f"eval_long_P@L2:   {summary.get('eval_long_P@L2', float('nan')):.6f}")
    print(f"eval_long_P@L5:   {summary.get('eval_long_P@L5', float('nan')):.6f}")
    print(f"eval_long_AUC:    {summary.get('eval_long_AUC', float('nan')):.6f}")
    print(f"train_loss:       {smooth_loss:.6f}")
    print(f"training_seconds: {t_train - t_start:.1f}")
    print(f"total_seconds:    {t_end - t_start:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"num_params:       {num_params(model)}")
    print(f"layer:            {layer}")
    print(f"output_dir:       {out_dir.resolve()}")
    print(f"results_tsv:      {args.results_tsv.resolve()}")


if __name__ == "__main__":
    main()
