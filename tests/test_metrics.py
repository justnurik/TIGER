import numpy as np

from tigerrec.eval.metrics import drop_seen, from_ranks, ranks_of


def test_metrics_by_hand():
    top = np.array([[7, 8, 9] + [0] * 7, [1, 2, 3] + [0] * 7, [4, 5, 6] + [0] * 7])
    r = ranks_of(top, np.array([9, 1, 99]))
    assert list(r) == [3, 1, 0]
    m = from_ranks(r)
    assert np.isclose(m["Recall@10"], 2 / 3) and np.isclose(m["NDCG@10"], (0.5 + 1) / 3)
    assert from_ranks(np.array([11]))["Recall@10"] == 0 and from_ranks(np.array([6]))["Recall@5"] == 0


def test_drop_seen():
    out = drop_seen(np.array([[5, 0, 3, 4, 2]]), [np.array([3])], k=10)
    assert list(out[0]) == [5, 4, 2] + [0] * 7
