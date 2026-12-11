import numpy as np
import torch

from tigerrec.models.tiger_dec import TigerDec
from tigerrec.models.tokenizer import add_collision_token


def small(n=60, k=5, seed=0):
    rng = np.random.default_rng(seed)
    sids, _ = add_collision_token(rng.integers(k, size=(n, 3)), np.arange(n))
    torch.manual_seed(seed)
    return sids, TigerDec(sids, d=32, layers=2, heads=4, p=0.0, max_len=6).eval()


def brute(m, hist, items):
    L = m.ix.L
    h_tok = m.ix.tok[hist[hist > 0]].flatten()
    out = []
    for i in items:
        y = m.ix.tok[i]
        seq = torch.cat([h_tok, y[:-1]])[None]
        lp = m(seq).log_softmax(-1)[0, -L:]
        out.append(lp.gather(-1, y[:, None]).sum().item())
    return np.array(out)


def test_wide_constrained_beam_equals_exhaustive_search():
    sids, m = small()
    h = torch.tensor([[3, 9, 4, 0, 0]])
    with torch.no_grad():
        exact = brute(m, h[0], range(1, len(sids) + 1))
    items, score = m.beam(h, B=len(sids), constrained=True)
    assert sorted(items[0].tolist()) == list(range(1, len(sids) + 1))
    assert np.allclose(score[0].numpy(), np.sort(exact)[::-1], atol=1e-4)
    assert np.allclose(exact[items[0].numpy() - 1], score[0].numpy(), atol=1e-4)


def test_future_does_not_affect_past():
    _, m = small()
    a = m.ix.tok[torch.tensor([[3, 4, 5, 1, 2]])].flatten(1)
    b = m.ix.tok[torch.tensor([[3, 4, 5, 9, 7]])].flatten(1)
    with torch.no_grad():
        assert torch.allclose(m(a)[:, :3 * m.ix.L], m(b)[:, :3 * m.ix.L], atol=1e-5)


def test_padding_does_not_affect_result():
    _, m = small()
    h1 = torch.tensor([[3, 9, 4]])
    h2 = torch.tensor([[3, 9, 4, 0, 0, 0]])
    it1, sc1 = m.beam(h1, B=20, constrained=True)
    it2, sc2 = m.beam(h2, B=20, constrained=True)
    assert (it1 == it2).all() and torch.allclose(sc1, sc2, atol=1e-5)
    # batching with different history lengths also matches single-item calls
    h = [np.array([1, 2, 3]), np.array([4]), np.array([9, 8, 7, 6])]
    a, _ = m.recommend(h, 6, B=30, constrained=True, bs=3)
    b, _ = m.recommend(h, 6, B=30, constrained=True, bs=1)
    assert (a == b).all()
