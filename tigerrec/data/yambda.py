"""Yambda-50M dataset preparation and global temporal split loader."""
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq


def prep_yambda(raw_dir: str | Path, out_dir: str | Path) -> dict:
    """Filter listens >=50%, restrict to embedded items, build 300d train / 30m gap / 1d test split."""
    t0 = time.time()
    raw = Path(raw_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Reading listens.parquet...", flush=True)
    tbl = pq.read_table(
        raw / "flat/50m/listens.parquet",
        columns=["uid", "timestamp", "item_id", "played_ratio_pct"],
    )
    tbl = tbl.filter(pc.greater_equal(tbl["played_ratio_pct"], 50))
    uids = tbl["uid"].to_numpy()
    ts = tbl["timestamp"].to_numpy()
    items = tbl["item_id"].to_numpy()
    del tbl
    print(f"Positive listens: {len(uids):,} ({time.time() - t0:.1f}s)", flush=True)

    print("Reading embeddings item_ids...", flush=True)
    emb_ids = pq.read_table(raw / "embeddings.parquet", columns=["item_id"])["item_id"].to_numpy()
    keep_mask = np.isin(items, emb_ids)
    uids, ts, items = uids[keep_mask], ts[keep_mask], items[keep_mask]
    del keep_mask
    print(f"After embedded-item filter: {len(uids):,} ({time.time() - t0:.1f}s)", flush=True)

    ts_max = int(ts.max())
    t_test = ts_max - 86400
    t_train_end = t_test - 1800
    t_val = t_train_end - 86400

    catalog_raw = np.unique(items[ts < t_val])
    n_items = len(catalog_raw)
    print(f"Catalog items (warm & embedded, t < t_val): {n_items:,}", flush=True)

    in_cat = np.isin(items, catalog_raw)
    uids, ts, items = uids[in_cat], ts[in_cat], items[in_cat]
    mapped_items = (np.searchsorted(catalog_raw, items) + 1).astype(np.int32)
    del items, in_cat

    print("Extracting catalog embeddings...", flush=True)
    emb_matrix = np.zeros((n_items, 128), dtype=np.float32)
    pf = pq.ParquetFile(raw / "embeddings.parquet")
    for rg in range(pf.num_row_groups):
        batch = pf.read_row_group(rg, columns=["item_id", "normalized_embed"])
        b_ids = batch["item_id"].to_numpy()
        mask = np.isin(b_ids, catalog_raw)
        if mask.any():
            pos = np.searchsorted(catalog_raw, b_ids[mask])
            vecs = np.vstack(batch["normalized_embed"].to_numpy(zero_copy_only=False)[mask]).astype(np.float32)
            emb_matrix[pos] = vecs
    np.save(out / "emb.npy", emb_matrix)
    del emb_matrix

    order = np.lexsort((ts, uids))
    uids, ts, mapped_items = uids[order], ts[order], mapped_items[order]

    uniq_u, inv_u = np.unique(uids, return_inverse=True)
    offsets = np.concatenate([[0], np.cumsum(np.bincount(inv_u))])
    np.savez(
        out / "interactions.npz",
        items=mapped_items,
        ts=ts,
        offsets=offsets,
        n_items=np.int64(n_items),
        t_val=np.int64(t_val),
        t_train_end=np.int64(t_train_end),
        t_test=np.int64(t_test),
    )

    info = {
        "n_users": int(len(uniq_u)),
        "n_items": int(n_items),
        "n_interactions": int(len(mapped_items)),
        "t_val": int(t_val),
        "t_train_end": int(t_train_end),
        "t_test": int(t_test),
        "ts_max": int(ts_max),
    }
    (out / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("Yambda prep done:", info, f"in {time.time() - t0:.1f}s", flush=True)
    return info


def load_yambda_split(data_dir: str | Path, max_hist: int = 50) -> dict:
    z = np.load(Path(data_dir) / "interactions.npz")
    items, ts, offsets = z["items"], z["ts"], z["offsets"]
    n_items = int(z["n_items"])
    t_val, t_train_end, t_test = int(z["t_val"]), int(z["t_train_end"]), int(z["t_test"])

    train_seqs, train_users = [], []
    val_users, val_hist, val_targets = [], [], []
    test_users, test_hist, test_targets = [], [], []
    all_train_items = []

    for u in range(len(offsets) - 1):
        a, b = int(offsets[u]), int(offsets[u + 1])
        s, t = items[a:b], ts[a:b]

        tr = s[t < t_val]
        if len(tr) > 0:
            all_train_items.append(tr)
        if len(tr) >= 2:
            train_users.append(u)
            train_seqs.append(tr)

        va = s[(t >= t_val) & (t < t_train_end)]
        if len(va) > 0 and len(tr) > 0:
            val_users.append(u)
            val_hist.append(tr[-max_hist:])
            val_targets.append(set(va.tolist()))

        hist_before_test = s[t < t_train_end]
        te = s[t >= t_test]
        if len(te) > 0 and len(hist_before_test) > 0:
            test_users.append(u)
            test_hist.append(hist_before_test[-max_hist:])
            test_targets.append(set(te.tolist()))

    counts = np.bincount(np.concatenate(all_train_items), minlength=n_items + 1)
    return {
        "n_items": n_items,
        "train_users": np.array(train_users, dtype=np.int64),
        "train": train_seqs,
        "counts": counts,
        "val": (np.array(val_users, dtype=np.int64), val_hist, val_targets),
        "test": (np.array(test_users, dtype=np.int64), test_hist, test_targets),
    }
