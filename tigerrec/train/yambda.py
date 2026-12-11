"""Yambda-50M training & evaluation pipelines (baselines, Lightning SASRec, Lightning TIGER)."""
import json
import tempfile
from collections import Counter
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import scipy.sparse as sp
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from ..data.amazon import pad
from ..data.yambda import load_yambda_split
from ..eval.metrics import multi_target_metrics
from ..models.sasrec import SASRec
from ..models.tiger import Tiger
from ..models.tokenizer import add_collision_token, rq_kmeans, rq_vae, usage
from ..utils import amp, device, n_params
from .tiger import _RandomStepDataset


def _save_result(name: str, metrics: dict, out_dir: str = "results", extra: dict | None = None) -> dict:
    res = {"name": name, **metrics, **(extra or {})}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(name, {k: round(v, 4) for k, v in res.items() if "@" in k}, flush=True)
    return res


def run_yambda_baselines(data_dir: str = "data/yambda_proc") -> None:
    sp_data = load_yambda_split(data_dir, max_hist=200)
    n_items, counts = sp_data["n_items"], sp_data["counts"]
    test_u, test_hist, test_targets = sp_data["test"]

    top_pop = np.argsort(-counts[1:])[:10] + 1
    _save_result("yambda_pop", multi_target_metrics(np.tile(top_pop, (len(test_u), 1)), test_targets))

    ppop_preds = np.zeros((len(test_u), 10), dtype=np.int64)
    for idx, hist in enumerate(test_hist):
        c = Counter(hist.tolist())
        ranked = [it for it, _ in c.most_common(10)]
        for fb in top_pop:
            if len(ranked) >= 10:
                break
            if int(fb) not in c:
                ranked.append(int(fb))
        ppop_preds[idx] = ranked[:10]
    _save_result("yambda_personal_pop", multi_target_metrics(ppop_preds, test_targets))

    rows, cols = [], []
    for u_idx, seq in enumerate(sp_data["train"]):
        uniq = np.unique(seq)
        rows.append(np.full(len(uniq), u_idx, dtype=np.int32))
        cols.append(uniq)
    ui = sp.csr_matrix(
        (np.ones(sum(len(r) for r in rows), dtype=np.float32), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(sp_data["train"]), n_items + 1),
    )
    item_norms = np.sqrt(np.asarray(ui.power(2).sum(axis=0)).ravel())
    item_norms[item_norms == 0] = 1.0
    ui_norm = ui @ sp.diags(1.0 / item_norms)
    iu_norm = ui_norm.T.tocsr()

    q_rows, q_cols = [], []
    for u_idx, hist in enumerate(test_hist):
        uniq = np.unique(hist[-50:])
        q_rows.append(np.full(len(uniq), u_idx, dtype=np.int32))
        q_cols.append(uniq)
    q_mat = sp.csr_matrix(
        (np.ones(sum(len(x) for x in q_rows), dtype=np.float32), (np.concatenate(q_rows), np.concatenate(q_cols))),
        shape=(len(test_u), n_items + 1),
    ) @ sp.diags(1.0 / item_norms)

    knn_preds = np.zeros((len(test_u), 10), dtype=np.int64)
    backoff = (1e-6 * counts / max(counts.max(), 1)).astype(np.float32)
    for a in range(0, len(test_u), 256):
        b = min(a + 256, len(test_u))
        dense = ((q_mat[a:b] @ iu_norm) @ ui_norm).toarray() + backoff
        dense[:, 0] = -np.inf
        top10 = np.argpartition(-dense, 10, axis=1)[:, :10]
        row_s = np.take_along_axis(dense, top10, axis=1)
        knn_preds[a:b] = np.take_along_axis(top10, np.argsort(-row_s, axis=1), axis=1)
    _save_result("yambda_itemknn", multi_target_metrics(knn_preds, test_targets))


class YambdaSASRecLitModule(pl.LightningModule):
    def __init__(self, sp_data: dict, d: int = 128, n_neg: int = 4096, bs: int = 512, max_len: int = 50):
        super().__init__()
        self.d, self.n_neg, self.bs, self.max_len = d, n_neg, bs, max_len
        self.model = SASRec(sp_data["n_items"], d=d, layers=2, heads=4, p=0.2, max_len=max_len)

        flat = np.concatenate(sp_data["train"])
        starts = np.concatenate([[0], np.cumsum([len(s) for s in sp_data["train"]])])
        lens = np.diff(starts)
        self.register_buffer("_flat", torch.from_numpy(flat.astype(np.int64)), persistent=False)
        self.register_buffer("_starts", torch.from_numpy(starts.astype(np.int64)), persistent=False)
        self.register_buffer("_lens", torch.from_numpy(lens.astype(np.int64)), persistent=False)
        self.register_buffer("_valid_u", torch.from_numpy(np.flatnonzero(lens >= 2).astype(np.int64)), persistent=False)

        val_u, val_hist, val_targets = sp_data["val"]
        vi = np.random.default_rng(0).permutation(len(val_u))[:2000]
        self._vh = [val_hist[i] for i in vi]
        self._vt = [val_targets[i] for i in vi]

    @torch.no_grad()
    def predict_repeat_ok(self, hist_list, k: int = 10, eval_bs: int = 512) -> np.ndarray:
        self.model.eval()
        dev = self.device
        all_v = self.model.item_vecs()
        preds = []
        for a in range(0, len(hist_list), eval_bs):
            bh = hist_list[a:a + eval_bs]
            seq = torch.from_numpy(pad(bh, self.max_len)).to(dev)
            last = (seq > 0).sum(dim=1) - 1
            with amp(dev):
                u_vec = self.model.encode(seq)[torch.arange(len(bh), device=dev), last]
                scores = u_vec @ all_v.T
            scores[:, 0] = -torch.inf
            preds.append(scores.topk(k).indices.cpu().numpy())
        return np.concatenate(preds, axis=0)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        dev = self.device
        u_pick = self._valid_u[torch.randint(len(self._valid_u), (self.bs,), device=dev)]
        u_start, u_len = self._starts[u_pick], self._lens[u_pick]
        end_off = (torch.rand(self.bs, device=dev) * (u_len - 1)).long() + 2
        win_len = end_off.clamp(max=self.max_len + 1)
        win_start = u_start + end_off - win_len
        grid = win_start[:, None] + torch.arange(self.max_len + 1, device=dev)
        seq = torch.where(grid < (u_start + end_off)[:, None], self._flat[grid.clamp(max=len(self._flat) - 1)], 0)
        return self.model.loss(seq, n_neg=self.n_neg)

    def validation_step(self, batch, batch_idx: int) -> None:
        val_m = multi_target_metrics(self.predict_repeat_ok(self._vh), self._vt)["NDCG@10"]
        self.log("val/ndcg10", val_m)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=0.01)


class YambdaTigerLitModule(pl.LightningModule):
    def __init__(
        self,
        sp_data: dict,
        sids: np.ndarray,
        bs: int = 256,
        max_len: int = 20,
        opt: str = "adamw",
        lr: float = 1e-3,
        wd: float = 0.01,
        warmup: int = 1000,
        decay_from: int = 10000,
    ):
        super().__init__()
        self.bs, self.max_len = bs, max_len
        self.opt_name, self.lr, self.wd = opt, lr, wd
        self.warmup, self.decay_from = warmup, decay_from
        self.model = Tiger(sids, d=128, d_kv=64, d_ff=1024, layers=4, heads=6, p=0.1)

        flat = np.concatenate(sp_data["train"])
        starts = np.concatenate([[0], np.cumsum([len(s) for s in sp_data["train"]])])
        lens = np.diff(starts)
        self.register_buffer("_flat", torch.from_numpy(flat.astype(np.int64)), persistent=False)
        self.register_buffer("_starts", torch.from_numpy(starts.astype(np.int64)), persistent=False)
        self.register_buffer("_lens", torch.from_numpy(lens.astype(np.int64)), persistent=False)
        self.register_buffer("_valid_u", torch.from_numpy(np.flatnonzero(lens >= 2).astype(np.int64)), persistent=False)
        self.register_buffer("_train_u", torch.from_numpy(sp_data["train_users"].astype(np.int64)), persistent=False)

        val_u, val_hist, val_targets = sp_data["val"]
        vi = np.random.default_rng(0).permutation(len(val_u))[:2000]
        self._vu = val_u[vi]
        self._vh = [val_hist[i] for i in vi]
        self._vt = [val_targets[i] for i in vi]

    @torch.no_grad()
    def predict_repeat_ok(self, users_arr, hist_list, beam: int = 50, eval_bs: int = 256) -> np.ndarray:
        self.model.eval()
        dev = self.device
        preds = []
        for a in range(0, len(hist_list), eval_bs):
            bh = hist_list[a:a + eval_bs]
            h_t = torch.from_numpy(pad(bh, self.max_len)).to(dev)
            u_t = torch.from_numpy(users_arr[a:a + eval_bs]).to(dev)
            with amp(dev):
                items, _ = self.model.beam(u_t, h_t, B=beam, constrained=True)
            preds.append(items[:, :10].cpu().numpy())
        return np.concatenate(preds, axis=0)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        dev = self.device
        u_pick = self._valid_u[torch.randint(len(self._valid_u), (self.bs,), device=dev)]
        u_start, u_len = self._starts[u_pick], self._lens[u_pick]
        pos_off = (torch.rand(self.bs, device=dev) * (u_len - 1)).long() + 1
        pos = u_start + pos_off
        h_len = pos_off.clamp(max=self.max_len)
        grid = (pos - h_len)[:, None] + torch.arange(self.max_len, device=dev)
        hist = torch.where(grid < pos[:, None], self._flat[grid.clamp(max=len(self._flat) - 1)], 0)
        return self.model.loss(self._train_u[u_pick], hist, self._flat[pos])

    def validation_step(self, batch, batch_idx: int) -> None:
        val_m = multi_target_metrics(self.predict_repeat_ok(self._vu, self._vh, beam=20), self._vt)["NDCG@10"]
        self.log("val/ndcg10", val_m)
        print(f"yambda step {self.global_step} val NDCG@10 {val_m:.4f}", flush=True)

    def configure_optimizers(self):
        if self.opt_name == "adafactor":
            from transformers.optimization import Adafactor

            opt = Adafactor(
                self.model.parameters(),
                lr=self.lr,
                relative_step=False,
                scale_parameter=False,
                warmup_init=False,
                weight_decay=self.wd,
            )
        else:
            opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / self.warmup, (max(s, self.decay_from) / self.decay_from) ** -0.5)
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


def _fit_yambda(lit: pl.LightningModule, steps: int, eval_every: int) -> float:
    train_loader = DataLoader(_RandomStepDataset(steps), batch_size=None)
    val_loader = DataLoader(TensorDataset(torch.zeros(1, dtype=torch.long)), batch_size=1)
    use_cuda = torch.cuda.is_available()
    with tempfile.TemporaryDirectory(prefix="pl_yambda_") as tmp_dir:
        ckpt_cb = ModelCheckpoint(dirpath=tmp_dir, monitor="val/ndcg10", mode="max", save_top_k=1, save_weights_only=True)
        trainer = pl.Trainer(
            max_steps=steps,
            val_check_interval=min(eval_every, steps),
            limit_val_batches=1,
            accelerator="gpu" if use_cuda else "cpu",
            devices=1,
            precision="bf16-mixed" if use_cuda else "32-true",
            gradient_clip_val=1.0,
            callbacks=[ckpt_cb],
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)
        if ckpt_cb.best_model_path:
            state = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=True)["state_dict"]
            lit.load_state_dict(state)
        best_val = float(ckpt_cb.best_model_score.item()) if ckpt_cb.best_model_score is not None else 0.0
    lit.to("cuda" if use_cuda else "cpu")
    return best_val


def run_yambda_sasrec(data_dir: str = "data/yambda_proc", steps: int = 30000, bs: int = 512, d: int = 128, n_neg: int = 4096) -> None:
    pl.seed_everything(0, workers=True)
    sp_data = load_yambda_split(data_dir, max_hist=50)
    lit = YambdaSASRecLitModule(sp_data, d=d, n_neg=n_neg, bs=bs)
    best_val = _fit_yambda(lit, steps, eval_every=3000)
    _, test_hist, test_targets = sp_data["test"]
    _save_result(
        "yambda_sasrec",
        multi_target_metrics(lit.predict_repeat_ok(test_hist), test_targets),
        extra={"val_NDCG@10": best_val, "params": n_params(lit.model), "n_neg": n_neg, "steps": steps},
    )


def run_yambda_tiger(
    data_dir: str = "data/yambda_proc",
    steps: int = 50000,
    bs: int = 256,
    k: int = 256,
    opt: str = "adamw",
    lr: float = 1e-3,
    wd: float = 0.01,
    warmup: int = 1000,
    decay_from: int = 10000,
    tok: str = "rqkmeans",
    tok_epochs: int = 500,
    name: str = "yambda_tiger",
) -> None:
    pl.seed_everything(0, workers=True)
    sp_data = load_yambda_split(data_dir, max_hist=20)
    emb = torch.from_numpy(np.load(Path(data_dir) / "emb.npy")).float().to(device())
    if tok == "rqvae":
        codes, tok_info = rq_vae(emb, levels=3, k=k, epochs=tok_epochs, bs=4096, lr=5e-4, opt_name="adamw")
    else:
        codes, tok_info = rq_kmeans(emb, levels=3, k=k)
    codes_np = codes.cpu().numpy()
    sids, group_sizes = add_collision_token(codes_np, np.random.default_rng(0).permutation(len(codes_np)))
    tok_info.update(
        usage=usage(codes_np, k),
        in_collision=float(group_sizes[group_sizes > 1].sum() / len(codes_np)),
        max_group=int(group_sizes.max()),
    )
    Path("sids").mkdir(exist_ok=True)
    np.save(f"sids/{name}.npy", sids)

    lit = YambdaTigerLitModule(sp_data, sids, bs=bs, opt=opt, lr=lr, wd=wd, warmup=warmup, decay_from=decay_from)
    best_val = _fit_yambda(lit, steps, eval_every=5000)
    test_u, test_hist, test_targets = sp_data["test"]
    _save_result(
        name,
        multi_target_metrics(lit.predict_repeat_ok(test_u, test_hist, beam=50), test_targets),
        extra={
            "val_NDCG@10": best_val,
            "params": n_params(lit.model),
            "tokenizer": tok_info,
            "steps": steps,
            "opt": opt,
            "lr": lr,
            "tok": tok,
        },
    )
