"""Non-neural baselines: training popularity and first-order Markov chain."""

import numpy as np
import scipy.sparse as sp


def _chunks(seq: list, chunk_size: int = 1024) -> list[list]:
    return [seq[i : i + chunk_size] for i in range(0, len(seq), chunk_size)]


def topk_from_scores(
    scores: np.ndarray, histories: list[np.ndarray], k: int = 10
) -> np.ndarray:
    masked = scores.copy()
    masked[:, 0] = -np.inf
    for user_idx, hist in enumerate(histories):
        masked[user_idx, hist] = -np.inf
    return np.argsort(-masked, axis=1, kind="stable")[:, :k]


def popularity(split, ev) -> np.ndarray:
    counts = split.item_counts().astype(float)
    batches = [
        topk_from_scores(np.tile(counts, (len(hist_batch), 1)), hist_batch)
        for hist_batch in _chunks(ev.hist)
    ]
    return np.concatenate(batches, axis=0)


def markov(split, ev) -> np.ndarray:
    vocab_size = split.n_items + 1
    src = np.concatenate([seq[:-1] for seq in split.train])
    dst = np.concatenate([seq[1:] for seq in split.train])
    transitions = sp.csr_matrix(
        (np.ones(len(src), dtype=np.float32), (src, dst)),
        shape=(vocab_size, vocab_size),
    )
    counts = split.item_counts()
    backoff = 1e-3 * counts / max(counts.max(), 1)
    batches = [
        topk_from_scores(
            transitions[[h[-1] for h in hist_batch]].toarray() + backoff, hist_batch
        )
        for hist_batch in _chunks(ev.hist)
    ]
    return np.concatenate(batches, axis=0)
