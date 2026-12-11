"""Sanity-checks for Beauty data, embeddings, and semantic ID code groups."""
import json
from pathlib import Path

import numpy as np

from ..data.amazon import load


def inspect_data(data_dir: str = "data/beauty", seed: int = 0) -> None:
    data_path = Path(data_dir)
    texts = json.loads((data_path / "texts.json").read_text(encoding="utf-8"))
    embeddings = np.load(data_path / "emb.npy")
    split = load(data_path, "loo")
    rng = np.random.default_rng(seed)

    print(f"Total items: {len(texts)}, emb shape: {embeddings.shape}, LOO users: {len(split.train)}")
    print("\n=== 5 sample item texts ===")
    sample_items = rng.choice(len(texts), size=5, replace=False)
    for item_idx in sample_items:
        print(f"[item {item_idx + 1}] {texts[item_idx][:200]}")

    print("\n=== 5 sample user histories (LOO train -> val -> test) ===")
    sample_users = rng.choice(len(split.train), size=5, replace=False)
    for u_pos in sample_users:
        hist = split.train[u_pos][-4:]
        hist_titles = [texts[i - 1].split(". Brand:")[0] for i in hist]
        val_title = texts[split.val.target[u_pos] - 1].split(". Brand:")[0]
        test_title = texts[split.test.target[u_pos] - 1].split(". Brand:")[0]
        print(f"User {split.train_users[u_pos]} (len={len(split.train[u_pos])}):")
        print(f"  last train: {hist_titles}")
        print(f"  val: {val_title} | test: {test_title}")

    print("\n=== Nearest neighbors by Sentence-T5 embeddings ===")
    for item_idx in sample_items[:3]:
        sims = embeddings @ embeddings[item_idx]
        sims[item_idx] = -np.inf
        top_nbrs = np.argsort(-sims)[:3]
        print(f"Query [{item_idx + 1}]: {texts[item_idx][:140]}")
        for nbr in top_nbrs:
            print(f"  sim={sims[nbr]:.3f} [{nbr + 1}]: {texts[nbr][:140]}")


def inspect_codes(data_dir: str, sids_path: str, n_groups: int = 4, seed: int = 0) -> None:
    texts = json.loads((Path(data_dir) / "texts.json").read_text(encoding="utf-8"))
    sids = np.load(sids_path)
    rng = np.random.default_rng(seed)
    c0_values, counts = np.unique(sids[:, 0], return_counts=True)
    eligible = c0_values[counts >= 5]
    chosen = rng.choice(eligible, size=min(n_groups, len(eligible)), replace=False)
    print(f"\n=== Code groups sharing level-0 code ({sids_path}) ===")
    for code0 in chosen:
        members = np.flatnonzero(sids[:, 0] == code0)
        picked = rng.choice(members, size=min(5, len(members)), replace=False)
        print(f"\nLevel-0 code = {code0} (total items: {len(members)}):")
        for idx in picked:
            print(f"  sid={sids[idx].tolist()} | {texts[idx][:150]}")
