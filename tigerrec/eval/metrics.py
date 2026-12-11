"""Full-catalog ranking metrics (single-target and multi-target Recall@K, NDCG@K)."""
import json
from pathlib import Path

import numpy as np


def ranks_of(topk: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return 1-based rank of target in topk per user, or 0 if not present."""
    hits = topk == target[:, None]
    return np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, 0)


def from_ranks(ranks: np.ndarray, ks: tuple[int, ...] = (5, 10)) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for k in ks:
        hit_mask = (ranks > 0) & (ranks <= k)
        discounts = 1.0 / np.log2(np.maximum(ranks, 1) + 1.0)
        metrics[f"Recall@{k}"] = float(hit_mask.mean())
        metrics[f"NDCG@{k}"] = float(np.where(hit_mask, discounts, 0.0).mean())
    return metrics


def multi_target_metrics(
    topk: np.ndarray,
    targets: list[set[int]],
    ks: tuple[int, ...] = (5, 10),
) -> dict[str, float]:
    """Multi-relevant Recall@K and NDCG@K (repeat listens allowed)."""
    max_k = max(ks)
    discounts = 1.0 / np.log2(np.arange(2, max_k + 2))
    cum_disc = np.cumsum(discounts)
    rec = {k: [] for k in ks}
    ndcg = {k: [] for k in ks}

    for row, rel in zip(topk, targets):
        if not rel:
            continue
        hits = np.array([1.0 if int(item) in rel else 0.0 for item in row[:max_k]], dtype=np.float64)
        n_rel = len(rel)
        for k in ks:
            h_k = hits[:k]
            rec[k].append(h_k.sum() / n_rel)
            dcg = float((h_k * discounts[:k]).sum())
            idcg = float(cum_disc[min(k, n_rel) - 1])
            ndcg[k].append(dcg / idcg if idcg > 0 else 0.0)

    out: dict[str, float] = {"n_users": float(len(rec[ks[0]]))}
    for k in ks:
        out[f"Recall@{k}"] = float(np.mean(rec[k]))
        out[f"NDCG@{k}"] = float(np.mean(ndcg[k]))
    return out


def drop_seen(ranked: np.ndarray, histories: list[np.ndarray], k: int = 10) -> np.ndarray:
    """Filter invalid (0) and previously seen items from ranked predictions."""
    filtered = np.zeros((len(ranked), k), dtype=np.int64)
    for user_idx, row in enumerate(ranked):
        valid = row[(row > 0) & ~np.isin(row, histories[user_idx])][:k]
        filtered[user_idx, :len(valid)] = valid
    return filtered


def _head_mask(item_counts: np.ndarray) -> np.ndarray:
    order = np.argsort(-item_counts, kind="stable")
    cutoff = np.searchsorted(np.cumsum(item_counts[order]), item_counts.sum() / 2.0) + 1
    is_head = np.zeros(len(item_counts), dtype=bool)
    is_head[order[:cutoff]] = True
    return is_head


def report(
    name: str,
    topk: np.ndarray,
    ev,
    counts: np.ndarray,
    out: str | Path = "results",
    extra: dict | None = None,
) -> dict:
    assert topk.shape == (len(ev.users), 10)
    ranks = ranks_of(topk, ev.target)
    result = {"name": name, "n_users": len(ranks), **from_ranks(ranks)}

    is_head = _head_mask(counts)
    for bucket, mask in (("head", is_head[ev.target]), ("tail", ~is_head[ev.target])):
        if mask.any():
            result[bucket] = {"share": float(mask.mean()), **from_ranks(ranks[mask])}

    if extra:
        result.update(extra)

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    np.savez(out_dir / f"{name}.npz", ranks=ranks, users=ev.users)
    summary = {k: round(v, 4) for k, v in result.items() if "@" in k}
    print(name, summary)
    return result
