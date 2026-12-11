"""Paired bootstrap significance tests across models and head/tail breakdown."""

import json
from pathlib import Path

import numpy as np

from .table import best

DEFAULT_PAIRS = [
    ("sasrec", "sasrec_text"),
    ("sasrec_text", "tiger_base"),
    ("sasrec_text", "tiger_base_constrained"),
    ("tiger_random_constrained", "tiger_base_constrained"),
    ("tiger_random", "tiger_base"),
    ("tiger_base_constrained", "tiger_h1_rqkmeans_constrained"),
    ("tiger_base_constrained", "tiger_h2_collab_constrained"),
    ("tiger_base_constrained", "tiger_h3_pop_constrained"),
    ("tiger_base_constrained", "tiger_h5_dec_constrained"),
]


def per_user_metrics(ranks: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    hit = (ranks > 0) & (ranks <= k)
    recall = hit.astype(np.float64)
    ndcg = np.where(hit, 1.0 / np.log2(np.maximum(ranks, 1) + 1.0), 0.0)
    return recall, ndcg


def paired_bootstrap(
    ra: np.ndarray, rb: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(ra)
    idx = rng.integers(0, n, size=(n_boot, n))
    out: dict = {}
    for metric, va, vb in zip(
        ("Recall@10", "NDCG@10"), per_user_metrics(ra), per_user_metrics(rb)
    ):
        diff = vb - va
        obs = float(diff.mean())
        boots = diff[idx].mean(axis=1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        p_val = float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))
        verdict = "лучше" if lo > 0 else ("хуже" if hi < 0 else "не значимо")
        out[metric] = {
            "diff": obs,
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "p": min(p_val, 1.0),
            "verdict": verdict,
        }
    return out


def _load_npz(entry: dict) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(entry["file"][:-4] + "npz")
    return z["users"], z["ranks"]


def compare_split(
    split: str = "loo", folder: str = "results", n_boot: int = 2000, seed: int = 0
) -> dict:
    models = best(split, folder)
    rows = []
    print(f"## Парный бутстрэп ({split}, B - A, 95% CI, n_boot={n_boot})\n")
    print("| A -> B | dRecall@10 [95% CI] | dNDCG@10 [95% CI] | вывод (NDCG@10) |")
    print("|---|---|---|---|")
    for ka, kb in DEFAULT_PAIRS:
        fa, fb = f"{split}_{ka}", f"{split}_{kb}"
        if fa not in models or fb not in models:
            continue
        ua, ra = _load_npz(models[fa])
        ub, rb = _load_npz(models[fb])
        assert np.array_equal(ua, ub), f"users mismatch: {fa} vs {fb}"
        res = paired_bootstrap(ra, rb, n_boot, seed)
        rc, nd = res["Recall@10"], res["NDCG@10"]
        print(
            f"| {ka} -> {kb} | {rc['diff']:+.4f} [{rc['ci_lo']:+.4f}, {rc['ci_hi']:+.4f}] "
            f"| {nd['diff']:+.4f} [{nd['ci_lo']:+.4f}, {nd['ci_hi']:+.4f}] | {nd['verdict']} |"
        )
        rows.append(
            {
                "a": models[fa]["name"],
                "b": models[fb]["name"],
                "pair": f"{ka} -> {kb}",
                **res,
            }
        )

    print(f"\n## Head / Tail ({split})\n")
    print("| модель | head R@10 | head N@10 | tail R@10 | tail N@10 | запуск |")
    print("|---|---|---|---|---|---|")
    ht = []
    for k, r in models.items():
        h, t = r.get("head", {}), r.get("tail", {})
        print(
            f"| {k} | {h.get('Recall@10', float('nan')):.4f} | {h.get('NDCG@10', float('nan')):.4f} "
            f"| {t.get('Recall@10', float('nan')):.4f} | {t.get('NDCG@10', float('nan')):.4f} | {r['name']} |"
        )
        ht.append({"key": k, "name": r["name"], "head": h, "tail": t})

    payload = {"split": split, "pairs": rows, "head_tail": ht}
    (Path(folder) / f"compare_{split}.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return payload
