import numpy as np
import pytest

from tigerrec.data.amazon import _loo, _temporal, load, save_dataset


def _make_synthetic(out, n_users=500, n_items=200, n_clusters=20, seed=0):
    rng = np.random.default_rng(seed)
    cluster = rng.integers(n_clusters, size=n_items)
    members = [np.flatnonzero(cluster == c) for c in range(n_clusters)]
    all_u, all_i, all_t = [], [], []
    for u in range(n_users):
        c, t, seen = rng.integers(n_clusters), rng.integers(10**6), set()
        for _ in range(rng.integers(6, 15)):
            pool = [i for i in members[c] if i not in seen]
            if pool:
                chosen = int(rng.choice(pool))
                seen.add(chosen)
                all_u.append(u); all_i.append(chosen + 1); all_t.append(t)
            t += int(rng.integers(1, 20000))
            c = (c + 1) % n_clusters
    save_dataset(out, np.array(all_u), np.array(all_i), np.array(all_t), [f"item {i}" for i in range(n_items)])


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    _make_synthetic(d)
    return d


@pytest.fixture(scope="module", params=["loo", "temporal"])
def split(path, request):
    return load(path, request.param)


def test_targets_not_in_train(split):
    train = {(u, i) for u, s in zip(split.train_users, split.train) for i in s}
    for ev in (split.val, split.test):
        assert len(ev.users) > 0
        assert not train & set(zip(ev.users, ev.target))


def test_target_not_in_history(split):
    for ev in (split.val, split.test):
        assert all(y not in h for h, y in zip(ev.hist, ev.target))


def test_history_is_strict_past(path, split):
    z = np.load(path / "interactions.npz")
    for ev in (split.val, split.test):
        for u, h, y in zip(ev.users, ev.hist, ev.target):
            seq = list(z["items"][z["offsets"][u]:z["offsets"][u + 1]])
            assert all(seq.index(i) < seq.index(y) for i in h)


def test_temporal_dates(path):
    s = load(path, "temporal")
    tv, tt = s.info["t_val"], s.info["t_test"]
    z = np.load(path / "interactions.npz")
    for u, seq in zip(s.train_users, s.train):
        a, b = z["offsets"][u], z["offsets"][u + 1]
        assert (z["ts"][a:a + len(seq)] < tv).all() and len(seq) <= b - a
    assert ((s.val.target_ts >= tv) & (s.val.target_ts < tt)).all()
    assert (s.test.target_ts >= tt).all()


def test_cold_filter_does_not_move_target_into_train():
    """Слайд 19 лекции 8: A B C D | X Y, где X и Y холодные. Юзер должен выпасть из теста, а не получить таргет D."""
    warm = [(np.array([1, 2, 3, 4]), np.array([1, 2, 3, 4]))] * 4
    bad = (np.array([1, 2, 3, 4, 5, 6]), np.array([1, 2, 3, 4, 100, 101]))
    s = _temporal(warm + [bad], 6, q_val=0.95, q_test=0.99)
    assert s.info["t_val"] > 4
    assert 4 not in s.test.users and 4 not in s.val.users
    assert s.info["test"]["only_cold"] == 1 and s.info["val"]["only_cold"] == 1


def test_temporal_everything_warm():
    s = _temporal([(np.array([1, 2, 3]), np.array([1, 5, 9])), (np.array([3, 2, 1]), np.array([2, 3, 10]))] * 5, 3, .6, .8)
    warm = set(np.concatenate(s.train))
    for ev in (s.val, s.test):
        assert set(ev.target) <= warm and all(set(h) <= warm for h in ev.hist)


def test_counts_only_from_train():
    s = _loo([(np.array([1, 2, 3, 4]), np.arange(4))], 4)
    assert list(s.item_counts()) == [0, 1, 1, 0, 0]
