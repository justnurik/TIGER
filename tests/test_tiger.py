import itertools

import numpy as np
import torch

from tigerrec.data.amazon import Split
from tigerrec.models.tiger import Tiger, examples
from tigerrec.models.tokenizer import add_collision_token, rq_kmeans


def small(n=60, k=5, seed=0):
    rng = np.random.default_rng(seed)
    sids, _ = add_collision_token(rng.integers(k, size=(n, 3)), np.arange(n))
    torch.manual_seed(seed)
    return sids, Tiger(sids, d=16, d_kv=8, d_ff=32, layers=1, heads=2).eval()


def brute(m, users, hist, items):
    x, mask = m.inputs(users, hist)
    out = []
    for i in items:
        y = m.ix.tok[i][None]
        dec = torch.nn.functional.pad(y[:, :-1], (1, 0))
        lp = m.t5(input_ids=x, attention_mask=mask, decoder_input_ids=dec).logits.log_softmax(-1)
        out.append(lp.gather(-1, y[..., None]).sum().item())
    return np.array(out)


def test_wide_constrained_beam_equals_exhaustive_search():
    sids, m = small()
    u, h = torch.tensor([7]), torch.tensor([[3, 9, 4, 0, 0]])
    with torch.no_grad():
        exact = brute(m, u, h, range(1, len(sids) + 1))
    items, score = m.beam(u, h, B=len(sids), constrained=True)
    assert sorted(items[0].tolist()) == list(range(1, len(sids) + 1))
    assert np.allclose(score[0].numpy(), np.sort(exact)[::-1], atol=1e-4)
    assert np.allclose(exact[items[0].numpy() - 1], score[0].numpy(), atol=1e-4)


def test_unconstrained_marks_invalid_as_zero():
    sids, m = small()
    items, _ = m.beam(torch.tensor([1, 2]), torch.tensor([[3, 0], [5, 6]]), B=200)
    valid = {tuple(s) for s in sids}
    n_all = np.prod(m.ix.sizes)
    assert (items == 0).any() and n_all > len(valid)
    for row in items.tolist():
        good = [i for i in row if i]
        assert len(good) == len(set(good))


def test_batching_does_not_change_result():
    _, m = small()
    h = [np.array([1, 2, 3]), np.array([4]), np.array([9, 8, 7, 6])]
    us = np.array([0, 1, 2])
    a, _ = m.recommend(us, h, 6, B=30, constrained=True, bs=3)
    b, _ = m.recommend(us, h, 6, B=30, constrained=True, bs=1)
    assert (a == b).all()


def test_collision_token():
    codes = np.array([[1, 1], [1, 1], [2, 0], [1, 1]])
    sids, sizes = add_collision_token(codes, np.array([2, 0, 5, 1]))
    assert sids[:, 2].tolist() == [2, 0, 0, 1] and sorted(sizes) == [1, 3]


def test_examples():
    s = Split(9, np.array([10, 11, 12]), [np.array([1, 2, 3]), np.array([4]), np.array([5, 6])], None, None)
    flat, start, pos, users = examples(s)
    got = [(u, flat[a:p].tolist(), int(flat[p])) for a, p, u in zip(start, pos, users)]
    assert got == [(10, [1], 2), (10, [1, 2], 3), (12, [5], 6)]


def test_rq_kmeans_residual_decreases():
    x = torch.randn(500, 8)
    errs = [rq_kmeans(x, l, 16)[1]["recon_mse"] for l in (1, 2, 3)]
    assert errs[0] > errs[1] > errs[2]
