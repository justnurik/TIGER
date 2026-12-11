import numpy as np
import torch

from tigerrec.models.sasrec import SASRec, windows


def test_causal_and_padding():
    m = SASRec(50, d=16).eval()
    a = torch.tensor([[3, 4, 5, 0, 0]])
    b = torch.tensor([[3, 4, 5, 9, 7]])
    assert torch.allclose(m.encode(a)[:, :3], m.encode(b)[:, :3], atol=1e-6)


def test_windows_cover_each_transition_once():
    s = np.arange(1, 48)
    got = [(x, y) for w in windows([s], 20) for x, y in zip(w[:-1], w[1:]) if y > 0]
    assert sorted(got) == [(i, i + 1) for i in range(1, 47)]


def test_recommend_never_returns_seen_or_pad():
    m = SASRec(30, d=16)
    hist = [np.arange(1, 16), np.array([3])]
    top = m.recommend(hist, 20)
    assert (top > 0).all() and all(not set(t) & set(h) for t, h in zip(top, hist))
