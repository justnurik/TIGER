"""Benchmark training step and top-10 inference cost vs catalog size (12k / 208k / 934k)."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..models.sasrec import SASRec
from ..models.tiger import Tiger
from ..utils import amp, device, n_params


def timed(fn, dev: torch.device, warmup: int = 3, reps: int = 10) -> tuple[float, float]:
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        fn()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    peak_gb = torch.cuda.max_memory_allocated() / (2**30) if dev.type == "cuda" else float("nan")
    return (time.perf_counter() - t0) / reps * 1e3, peak_gb


def synthetic_sids(n_items: int, k: int = 256) -> np.ndarray:
    codes = np.random.default_rng(0).choice(k**3, size=n_items, replace=False)
    return np.stack([codes // k**2, (codes // k) % k, codes % k, np.zeros(n_items, dtype=np.int64)], axis=1)


def bench_model(kind: str, n_items: int, bs: int, seq_len: int, d: int, n_neg: int, beam: int, reps: int, dev: torch.device) -> dict:
    seq = torch.randint(1, n_items + 1, (bs, seq_len + 1), device=dev)
    users = torch.arange(bs, device=dev)
    model = Tiger(synthetic_sids(n_items)).to(dev) if kind == "tiger" else SASRec(n_items, d=d, max_len=seq_len).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    neg = n_neg if kind == "sasrec_neg" else 0

    def train_step() -> None:
        with amp(dev):
            loss = model.loss(users, seq[:, :-1], seq[:, -1]) if kind == "tiger" else model.loss(seq, neg)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def infer_step() -> None:
        with amp(dev):
            if kind == "tiger":
                model.beam(users, seq[:, :-1], beam)
            else:
                (model.encode(seq[:, :-1])[:, -1] @ model.item_vecs().T).topk(10)

    model.train()
    train_ms, train_gb = timed(train_step, dev, reps=reps)
    del optimizer
    model.zero_grad(set_to_none=True)

    model.eval()
    infer_ms, infer_gb = timed(infer_step, dev, reps=reps)
    return {
        "train_ms": train_ms,
        "train_gb": train_gb,
        "infer_ms": infer_ms,
        "infer_gb": infer_gb,
        "params": n_params(model),
    }


def run_scale_bench(
    items: list[int] = (12101, 207600, 934057),
    bs: int = 256,
    seq_len: int = 20,
    d: int = 64,
    n_neg: int = 4096,
    beam: int = 50,
    reps: int = 10,
    out: str = "results/scale.json",
) -> list[dict]:
    dev = device()
    rows = []
    for n_items in items:
        for kind in ("sasrec_full", "sasrec_neg", "tiger"):
            try:
                metrics = bench_model(kind, n_items, bs, seq_len, d, n_neg, beam, reps, dev)
            except torch.OutOfMemoryError:
                metrics = {"oom": True}
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            row = {"items": n_items, "model": kind, **metrics}
            rows.append(row)
            print(row)

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"args": {"items": list(items), "bs": bs, "len": seq_len, "d": d, "n_neg": n_neg, "beam": beam, "reps": reps}, "rows": rows}, indent=1),
        encoding="utf-8",
    )
    return rows
