"""Amazon 5-core dataset preparation, leave-one-out and global temporal splits."""
import ast
import gzip
import json
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SNAP_URL = "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
EXPECTED_SIZES = {"Beauty": (22363, 12101, 198502)}


def _read_gzip_lines(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        yield from fh


def _fetch_raw(filename: str, raw_dir: Path) -> Path:
    path = raw_dir / filename
    if not path.exists():
        print("downloading", SNAP_URL + filename)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(SNAP_URL + filename, tmp)
        tmp.rename(path)
    return path


def save_dataset(
    out: str | Path,
    users: np.ndarray,
    items: np.ndarray,
    ts: np.ndarray,
    texts: list[str],
) -> None:
    """Save interactions with users in 0..U-1, items in 1..N (0 = pad), sorted by (user, ts)."""
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets = np.concatenate([[0], np.cumsum(np.bincount(users))])
    np.savez(out_dir / "interactions.npz", items=items, ts=ts, offsets=offsets)
    (out_dir / "texts.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")


def prepare_amazon(
    category: str = "Beauty",
    out: str | Path = "data/beauty",
    raw: str | Path = "data/raw",
    seed: int = 0,
) -> tuple[int, int, int]:
    raw_dir = Path(raw)
    raw_dir.mkdir(parents=True, exist_ok=True)
    reviews_path = _fetch_raw(f"reviews_{category}_5.json.gz", raw_dir)
    rows = [
        (rec["reviewerID"], rec["asin"], int(rec["unixReviewTime"]))
        for rec in map(json.loads, _read_gzip_lines(reviews_path))
    ]

    uniq_users = {u: idx for idx, u in enumerate(sorted({r[0] for r in rows}))}
    asins = sorted({r[1] for r in rows})
    perm = np.random.default_rng(seed).permutation(len(asins))
    uniq_items = {asin: int(pos) + 1 for asin, pos in zip(asins, perm)}

    users = np.array([uniq_users[r[0]] for r in rows])
    items = np.array([uniq_items[r[1]] for r in rows])
    ts = np.array([r[2] for r in rows])
    order = np.lexsort((np.arange(len(rows)), ts, users))
    users, items, ts = users[order], items[order], ts[order]

    texts = [""] * len(asins)
    meta_path = _fetch_raw(f"meta_{category}.json.gz", raw_dir)
    for line in _read_gzip_lines(meta_path):
        meta = ast.literal_eval(line)
        asin = meta["asin"]
        if asin in uniq_items:
            cats = " > ".join(meta.get("categories", [[]])[0])
            texts[uniq_items[asin] - 1] = (
                f"Title: {meta.get('title', '')}. Brand: {meta.get('brand', '')}. "
                f"Price: {meta.get('price', '')}. Categories: {cats}."
            )

    got = (len(uniq_users), len(uniq_items), len(rows))
    print("users, items, interactions:", got, "| без метаданных:", sum(not t for t in texts))
    if category in EXPECTED_SIZES and got != EXPECTED_SIZES[category]:
        print("ВНИМАНИЕ: не совпало с размерами из статьи", EXPECTED_SIZES[category])
    save_dataset(out, users, items, ts, texts)
    return got


@dataclass
class Eval:
    users: np.ndarray
    hist: list[np.ndarray]
    target: np.ndarray
    target_ts: np.ndarray


@dataclass
class Split:
    n_items: int
    train_users: np.ndarray
    train: list[np.ndarray]
    val: Eval
    test: Eval
    info: dict = field(default_factory=dict)

    def item_counts(self) -> np.ndarray:
        """Training-only item frequencies; sole source of popularity across the project."""
        return np.bincount(np.concatenate(self.train), minlength=self.n_items + 1)


def load(path: str | Path, kind: str = "loo") -> Split:
    data_dir = Path(path)
    z = np.load(data_dir / "interactions.npz")
    items, ts, offsets = z["items"], z["ts"], z["offsets"]
    n_items = len(json.loads((data_dir / "texts.json").read_text(encoding="utf-8")))
    seqs = [(items[a:b], ts[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]
    return {"loo": _loo, "temporal": _temporal}[kind](seqs, n_items)


def _loo(seqs: list[tuple[np.ndarray, np.ndarray]], n_items: int) -> Split:
    kept = [(u, s, t) for u, (s, t) in enumerate(seqs) if len(s) >= 3]
    users = np.array([u for u, _, _ in kept])

    def build_eval(offset: int) -> Eval:
        return Eval(
            users=users,
            hist=[s[:-offset] for _, s, _ in kept],
            target=np.array([s[-offset] for _, s, _ in kept]),
            target_ts=np.array([t[-offset] for _, _, t in kept]),
        )

    return Split(
        n_items=n_items,
        train_users=users,
        train=[s[:-2] for _, s, _ in kept],
        val=build_eval(2),
        test=build_eval(1),
        info={"kind": "loo"},
    )


def _temporal(
    seqs: list[tuple[np.ndarray, np.ndarray]],
    n_items: int,
    q_val: float = 0.8,
    q_test: float = 0.9,
) -> Split:
    all_ts = np.concatenate([t for _, t in seqs])
    t_val, t_test = np.quantile(all_ts, [q_val, q_test], method="higher")

    train_users, train_seqs = [], []
    for u, (s, t) in enumerate(seqs):
        if (t < t_val).any():
            train_users.append(u)
            train_seqs.append(s[t < t_val])

    warm = np.zeros(n_items + 1, dtype=bool)
    warm[np.concatenate(train_seqs)] = True
    info: dict = {"kind": "temporal", "t_val": int(t_val), "t_test": int(t_test)}

    def build_eval(name: str, lo: float, hi: float) -> Eval:
        eval_u, eval_h, eval_y, eval_ty = [], [], [], []
        only_cold, no_history = 0, 0
        for u, (s, t) in enumerate(seqs):
            in_period = (t >= lo) & (t < hi)
            if not in_period.any():
                continue
            candidates = np.flatnonzero(in_period & warm[s])
            if len(candidates) == 0:
                only_cold += 1
                continue
            target_idx = candidates[-1]
            hist = s[:target_idx][warm[s[:target_idx]]]
            if len(hist) == 0:
                no_history += 1
                continue
            eval_u.append(u)
            eval_h.append(hist)
            eval_y.append(s[target_idx])
            eval_ty.append(t[target_idx])

        info[name] = {"users": len(eval_u), "only_cold": only_cold, "no_history": no_history}
        return Eval(np.array(eval_u), eval_h, np.array(eval_y), np.array(eval_ty))

    val_ev = build_eval("val", t_val, t_test)
    test_ev = build_eval("test", t_test, np.inf)
    return Split(n_items, np.array(train_users), train_seqs, val_ev, test_ev, info)


def pad(seqs: list[np.ndarray], max_len: int) -> np.ndarray:
    padded = np.zeros((len(seqs), max_len), dtype=np.int64)
    for idx, seq in enumerate(seqs):
        tail = seq[-max_len:]
        padded[idx, :len(tail)] = tail
    return padded


def encode_texts(data_dir: str | Path, model_name: str = "sentence-transformers/sentence-t5-base") -> tuple[int, int]:
    """Encode item texts with Sentence-T5 and save L2-normalized float32 embeddings."""
    from sentence_transformers import SentenceTransformer

    path = Path(data_dir)
    texts = json.loads((path / "texts.json").read_text(encoding="utf-8"))
    encoder = SentenceTransformer(model_name)
    embeddings = encoder.encode(
        texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True
    )
    np.save(path / "emb.npy", embeddings.astype("float32"))
    return embeddings.shape
