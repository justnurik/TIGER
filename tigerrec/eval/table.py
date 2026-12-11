"""Summary markdown table selecting the best hyperparameter run per model by validation NDCG@10."""
import glob
import json
import re

import numpy as np

COLS = ["Recall@5", "NDCG@5", "Recall@10", "NDCG@10"]
PAPER = [
    ("TIGER (статья)", [0.0454, 0.0321, 0.0648, 0.0384]),
    ("SASRec (статья)", [0.0387, 0.0249, 0.0605, 0.0318]),
]


def ci(npz_path: str) -> float:
    ranks = np.load(npz_path)["ranks"]
    gains = np.where((ranks > 0) & (ranks <= 10), 1.0 / np.log2(np.maximum(ranks, 1) + 1.0), 0.0)
    return float(1.96 * gains.std() / np.sqrt(len(gains)))


def best(split: str, folder: str = "results") -> dict[str, dict]:
    selected: dict[str, dict] = {}
    for path in sorted(glob.glob(f"{folder}/{split}_*.json")):
        if path.endswith(f"compare_{split}.json"):
            continue
        with open(path, encoding="utf-8") as fh:
            record = json.load(fh)
        model_key = re.sub(r"__.*?(?=_constrained$|$)", "", record["name"])
        record["file"] = path
        if model_key not in selected or record.get("val_NDCG@10", 0.0) > selected[model_key].get("val_NDCG@10", 0.0):
            selected[model_key] = record
    return selected


def print_table(split: str, folder: str = "results") -> None:
    header = (
        "| модель | "
        + " | ".join(COLS)
        + " | ±NDCG@10 | NDCG@10 tail | invalid@10 | val NDCG@10 | запуск |\n|"
        + "---|" * 10
    )
    print(header)
    for model_key, rec in best(split, folder).items():
        tail_ndcg = rec.get("tail", {}).get("NDCG@10", float("nan"))
        inv_str = f"{rec['invalid@10']:.2%}" if "invalid@10" in rec else ""
        val_str = f"{rec['val_NDCG@10']:.4f}" if "val_NDCG@10" in rec else ""
        metrics_str = " | ".join(f"{rec[col]:.4f}" for col in COLS)
        ci_val = ci(rec["file"][:-4] + "npz")
        print(
            f"| {model_key} | {metrics_str} | {ci_val:.4f} | {tail_ndcg:.4f} "
            f"| {inv_str} | {val_str} | {rec['name']} |"
        )
    if split == "loo":
        for paper_name, vals in PAPER:
            metrics_str = " | ".join(f"{val:.4f}" for val in vals)
            print(f"| {paper_name} | {metrics_str} | | | | | |")
