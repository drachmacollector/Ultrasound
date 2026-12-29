"""
src/data/class_weights.py

Computes inverse-frequency class weights from train.csv and persists them to
data/processed/class_weights.json, which every config reads.

Usage:  python -m src.data.class_weights

Weighting formula: w_i = (N_total / (N_classes * N_i)) / mean(all w_i)
This normalizes so the average weight is 1.0, which avoids needing to tune
the learning rate relative to the loss scale when switching imbalance strategies.

The weights go into the cross-entropy loss of every arm except those that balance
classes by sampling (src/train/sampler.py).
"""
import json
from pathlib import Path

import pandas as pd

from src.data.dataset import CANONICAL_CLASSES

def compute_class_weights(train_csv: str = "data/splits/train.csv",
                           out_path: str = "data/processed/class_weights.json"):
    df = pd.read_csv(train_csv)
    counts = df["plane_label"].value_counts().reindex(CANONICAL_CLASSES).fillna(0)
    assert (counts > 0).all(), f"A class has zero training images: {counts[counts == 0]}"

    total = counts.sum()
    n_classes = len(CANONICAL_CLASSES)
    # inverse-frequency weighting, normalized so weights average to 1.0
    raw_weights = total / (n_classes * counts)
    weights = (raw_weights / raw_weights.mean()).to_dict()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(weights, f, indent=2)

    print("Class counts:\n", counts)
    print("\nComputed weights (inverse-frequency, normalized to mean=1.0):\n", weights)
    return weights

if __name__ == "__main__":
    compute_class_weights()
