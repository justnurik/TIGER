"""PyTorch Lightning training pipelines for Semantic ID tokenizers, TIGER (T5), and H5 (decoder-only)."""
import json
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from ..data.amazon import load
from ..eval.metrics import from_ranks, ranks_of, report
from ..models.sasrec import windows
from ..models.tiger import Tiger, examples
from ..models.tiger_dec import TigerDec
from ..models.tokenizer import add_collision_token, rq_kmeans, rq_vae, usage
from ..utils import device, n_params, seed_all


@dataclass
class TokenizerConfig:
    out: str
    data: str = "data/beauty"
    split: str = "loo"
    method: str = "rqvae"
    collab: str | None = None
    alpha: float = 0.5
    collision: str = "arbitrary"
    from_codes: str | None = None
    levels: int = 3
    k: int = 256
    epochs: int = 3000
    lr: float = 5e-4
    opt: str = "adamw"
    seed: int = 0


@dataclass
class TigerConfig:
    sids: str
    data: str = "data/beauty"
    split: str = "loo"
    name: str = "tiger"
    d: int = 128
    d_kv: int = 64
    d_ff: int = 1024
    layers: int = 4
    heads: int = 6
    dropout: float = 0.1
    max_len: int = 20
    lr: float = 1e-3
    wd: float = 0.01
    opt: str = "adamw"
    warmup: int = 1000
    decay_from: int = 10000
    bs: int = 256
    steps: int = 200000
    eval_every: int = 5000
    val_users: int = 5000
    val_beam: int = 20
    beam: int = 50
    patience: int = 6
    seed: int = 0


@dataclass
class TigerDecConfig:
    sids: str
    data: str = "data/beauty"
    split: str = "loo"
    name: str = "tiger_h5_dec"
    d: int = 256
    layers: int = 6
    heads: int = 8
    dropout: float = 0.1
    max_len: int = 20
    lr: float = 1e-3
    wd: float = 0.01
    warmup: int = 500
    decay_from: int = 5000
    bs: int = 256
    steps: int = 60000
    eval_every: int = 2000
    val_users: int = 5000
    val_beam: int = 20
    beam: int = 50
    patience: int = 6
    seed: int = 0


class _RandomStepDataset(IterableDataset):
    """Yields `steps` dummy indices; actual batch sampling runs directly on GPU in training_step."""

    def __init__(self, steps: int):
        self.steps = steps

    def __iter__(self):
        for step in range(self.steps):
            yield step


def run_tokenizer(cfg: TokenizerConfig) -> dict:
    seed_all(cfg.seed)
    counts = load(cfg.data, cfg.split).item_counts()[1:]
    emb = torch.from_numpy(np.load(Path(cfg.data) / "emb.npy")).float()

    if cfg.collab:
        assert Path(cfg.collab).name.startswith(cfg.split), "SASRec must be trained on the same split"
        collab = torch.from_numpy(np.load(cfg.collab)).float()
        warm = torch.from_numpy(counts > 0)
        collab = F.normalize(collab - collab[warm].mean(dim=0), dim=1) * warm[:, None]
        emb = torch.cat(
            [(1.0 - cfg.alpha) ** 0.5 * F.normalize(emb, dim=1), (cfg.alpha ** 0.5) * collab],
            dim=1,
        )
    emb = emb.to(device())

    if cfg.from_codes:
        codes = torch.from_numpy(np.load(cfg.from_codes)[:, :-1])
        info: dict = {}
    elif cfg.method == "random":
        codes = torch.randint(cfg.k, (len(emb), cfg.levels))
        info = {}
    elif cfg.method == "rqkmeans":
        codes, info = rq_kmeans(emb, cfg.levels, cfg.k)
    else:
        codes, info = rq_vae(emb, cfg.levels, cfg.k, cfg.epochs, lr=cfg.lr, opt_name=cfg.opt)
    codes_np = codes.cpu().numpy()

    rnd = np.random.default_rng(cfg.seed).permutation(len(codes_np))
    order = rnd if cfg.collision == "arbitrary" else np.lexsort((rnd, -counts)).argsort()
    sids, group_sizes = add_collision_token(codes_np, order)

    info.update(
        usage=usage(codes_np, cfg.k),
        in_collision=float(group_sizes[group_sizes > 1].sum() / len(codes_np)),
        max_group=int(group_sizes.max()),
        args=asdict(cfg),
    )
    out_path = Path(cfg.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, sids)
    out_path.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print({k: v for k, v in info.items() if k != "args"})
    return info


class TigerLitModule(pl.LightningModule):
    def __init__(self, split, sids: np.ndarray, cfg: TigerConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Tiger(sids, cfg.d, cfg.d_kv, cfg.d_ff, cfg.layers, cfg.heads, cfg.dropout)
        flat, start, pos, users = examples(split)
        self.register_buffer("_flat", torch.from_numpy(np.asarray(flat)), persistent=False)
        self.register_buffer("_start", torch.from_numpy(np.asarray(start)), persistent=False)
        self.register_buffer("_pos", torch.from_numpy(np.asarray(pos)), persistent=False)
        self.register_buffer("_users", torch.from_numpy(np.asarray(users)), persistent=False)

        val_idx = np.random.default_rng(0).permutation(len(split.val.users))[:cfg.val_users]
        self._val_hist = [split.val.hist[i] for i in val_idx]
        self._val_users = split.val.users[val_idx]
        self._val_targets = split.val.target[val_idx]
        self.best_val, self.t0, self.t_best = -1.0, time.time(), 0.0

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        dev = self.device
        idx = torch.randint(len(self._pos), (self.cfg.bs,), device=dev)
        h_len = (self._pos[idx] - self._start[idx]).clamp(max=self.cfg.max_len)
        grid = (self._pos[idx] - h_len)[:, None] + torch.arange(self.cfg.max_len, device=dev)
        hist = torch.where(grid < self._pos[idx][:, None], self._flat[grid.clamp(max=len(self._flat) - 1)], 0)
        loss = self.model.loss(self._users[idx], hist, self._flat[self._pos[idx]])
        self.log("train/loss", loss, on_step=True, on_epoch=False)
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        top, inv = self.model.recommend(self._val_users, self._val_hist, self.cfg.max_len, B=self.cfg.val_beam)
        val_ndcg = from_ranks(ranks_of(top, self._val_targets))["NDCG@10"]
        if val_ndcg > self.best_val:
            self.best_val = val_ndcg
            self.t_best = time.time() - self.t0
        self.log("val/ndcg10", val_ndcg)
        self.log("val/invalid10", inv)
        print(
            f"step {self.global_step} val NDCG@10 {val_ndcg:.4f} best {self.best_val:.4f} "
            f"invalid {inv:.4f} {time.time() - self.t0:.0f}s",
            flush=True,
        )

    def configure_optimizers(self):
        if self.cfg.opt == "adafactor":
            from transformers.optimization import Adafactor

            opt = Adafactor(
                self.model.parameters(),
                lr=self.cfg.lr,
                relative_step=False,
                scale_parameter=True,
                warmup_init=False,
                weight_decay=self.cfg.wd,
            )
        else:
            opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: min((s + 1) / self.cfg.warmup, (max(s, self.cfg.decay_from) / self.cfg.decay_from) ** -0.5),
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


class TigerDecLitModule(pl.LightningModule):
    def __init__(self, split, sids: np.ndarray, cfg: TigerDecConfig):
        super().__init__()
        self.cfg = cfg
        self.model = TigerDec(sids, cfg.d, cfg.layers, cfg.heads, cfg.dropout, cfg.max_len)
        self.register_buffer("_windows", torch.from_numpy(windows(split.train, cfg.max_len)), persistent=False)

        val_idx = np.random.default_rng(0).permutation(len(split.val.users))[:cfg.val_users]
        self._val_hist = [split.val.hist[i] for i in val_idx]
        self._val_targets = split.val.target[val_idx]
        self.best_val, self.t0, self.t_best = -1.0, time.time(), 0.0

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        idx = torch.randint(len(self._windows), (self.cfg.bs,), device=self.device)
        loss = self.model.loss(self._windows[idx])
        self.log("train/loss", loss, on_step=True, on_epoch=False)
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        top, inv = self.model.recommend(self._val_hist, self.cfg.max_len, B=self.cfg.val_beam)
        val_ndcg = from_ranks(ranks_of(top, self._val_targets))["NDCG@10"]
        if val_ndcg > self.best_val:
            self.best_val = val_ndcg
            self.t_best = time.time() - self.t0
        self.log("val/ndcg10", val_ndcg)
        self.log("val/invalid10", inv)

    def configure_optimizers(self):
        if self.cfg.opt == "adafactor":
            from transformers.optimization import Adafactor

            opt = Adafactor(
                self.model.parameters(),
                lr=self.cfg.lr,
                relative_step=False,
                scale_parameter=True,
                warmup_init=False,
                weight_decay=self.cfg.wd,
            )
        else:
            opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: min((s + 1) / self.cfg.warmup, (max(s, self.cfg.decay_from) / self.cfg.decay_from) ** -0.5),
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


def _fit_step_module(lit: pl.LightningModule, steps: int, eval_every: int, patience: int):
    train_loader = DataLoader(_RandomStepDataset(steps), batch_size=None)
    val_loader = DataLoader(TensorDataset(torch.zeros(1, dtype=torch.long)), batch_size=1)
    use_cuda = torch.cuda.is_available()

    with tempfile.TemporaryDirectory(prefix="pl_tiger_") as tmp_dir:
        ckpt_cb = ModelCheckpoint(dirpath=tmp_dir, monitor="val/ndcg10", mode="max", save_top_k=1, save_weights_only=True)
        early_cb = EarlyStopping(monitor="val/ndcg10", mode="max", patience=patience)
        trainer = pl.Trainer(
            max_steps=steps,
            val_check_interval=min(eval_every, steps),
            limit_val_batches=1,
            accelerator="gpu" if use_cuda else "cpu",
            devices=1,
            precision="bf16-mixed" if use_cuda else "32-true",
            gradient_clip_val=1.0,
            callbacks=[ckpt_cb, early_cb],
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)
        if ckpt_cb.best_model_path:
            state = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=True)["state_dict"]
            lit.load_state_dict(state)
        best_val = float(ckpt_cb.best_model_score.item()) if ckpt_cb.best_model_score is not None else lit.best_val
    return lit.model.to("cuda" if use_cuda else "cpu"), best_val, lit.t_best


def train_tiger(split, sids: np.ndarray, cfg: TigerConfig):
    pl.seed_everything(cfg.seed, workers=True)
    lit = TigerLitModule(split, sids, cfg)
    return _fit_step_module(lit, cfg.steps, cfg.eval_every, cfg.patience)


def train_tiger_dec(split, sids: np.ndarray, cfg: TigerDecConfig):
    pl.seed_everything(cfg.seed, workers=True)
    lit = TigerDecLitModule(split, sids, cfg)
    return _fit_step_module(lit, cfg.steps, cfg.eval_every, cfg.patience)


def run_tiger(cfg: TigerConfig) -> None:
    split = load(cfg.data, cfg.split)
    meta = json.loads(Path(cfg.sids).with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["args"]["split"] == cfg.split, "semantic IDs were built on a different split"

    model, best_val, t_best = train_tiger(split, np.load(cfg.sids), cfg)
    run_name = f"{cfg.split}_{cfg.name}"
    Path("ckpt").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"ckpt/{run_name}.pt")
    extra = {
        "val_NDCG@10": best_val,
        "time_to_best_s": round(t_best, 1),
        "params": n_params(model),
        "args": asdict(cfg),
        "tokenizer": meta,
    }
    for suffix, constrained in (("", False), ("_constrained", True)):
        t_inf = time.time()
        top, inv_rate = model.recommend(split.test.users, split.test.hist, cfg.max_len, cfg.beam, constrained)
        report(
            run_name + suffix,
            top,
            split.test,
            split.item_counts(),
            extra={**extra, "invalid@10": inv_rate, "infer_s": round(time.time() - t_inf, 1)},
        )


def run_tiger_dec(cfg: TigerDecConfig) -> None:
    split = load(cfg.data, cfg.split)
    meta = json.loads(Path(cfg.sids).with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["args"]["split"] == cfg.split, "semantic IDs were built on a different split"

    model, best_val, t_best = train_tiger_dec(split, np.load(cfg.sids), cfg)
    run_name = f"{cfg.split}_{cfg.name}"
    Path("ckpt").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"ckpt/{run_name}.pt")
    extra = {
        "val_NDCG@10": best_val,
        "time_to_best_s": round(t_best, 1),
        "params": n_params(model),
        "args": asdict(cfg),
        "tokenizer": meta,
    }
    for suffix, constrained in (("", False), ("_constrained", True)):
        t_inf = time.time()
        top, inv_rate = model.recommend(split.test.hist, cfg.max_len, cfg.beam, constrained)
        report(
            run_name + suffix,
            top,
            split.test,
            split.item_counts(),
            extra={**extra, "invalid@10": inv_rate, "infer_s": round(time.time() - t_inf, 1)},
        )
