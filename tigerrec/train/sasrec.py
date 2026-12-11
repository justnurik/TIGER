"""PyTorch Lightning training pipeline for SASRec."""
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile

import lightning.pytorch as pl
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from ..data.amazon import load
from ..eval.metrics import from_ranks, ranks_of, report
from ..models.sasrec import SASRec, windows
from ..utils import n_params


@dataclass
class SASRecConfig:
    data: str = "data/beauty"
    split: str = "loo"
    name: str = "sasrec"
    text: bool = False
    n_neg: int = 0
    d: int = 64
    layers: int = 2
    heads: int = 2
    dropout: float = 0.3
    max_len: int = 20
    lr: float = 1e-3
    wd: float = 0.01
    bs: int = 256
    epochs: int = 200
    patience: int = 15
    seed: int = 0


class SASRecLitModule(pl.LightningModule):
    def __init__(self, split, cfg: SASRecConfig, text: torch.Tensor | None = None):
        super().__init__()
        self.split = split
        self.cfg = cfg
        self.model = SASRec(split.n_items, cfg.d, cfg.layers, cfg.heads, cfg.dropout, cfg.max_len, text)
        self.best_val = -1.0

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        (seq,) = batch
        loss = self.model.loss(seq, self.cfg.n_neg)
        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        preds = self.model.recommend(self.split.val.hist, self.cfg.max_len)
        val_ndcg = from_ranks(ranks_of(preds, self.split.val.target))["NDCG@10"]
        if val_ndcg > self.best_val:
            self.best_val = val_ndcg
        self.log("val/ndcg10", val_ndcg, prog_bar=True, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.wd)


def train_sasrec(split, cfg: SASRecConfig, text: torch.Tensor | None = None):
    pl.seed_everything(cfg.seed, workers=True)
    lit = SASRecLitModule(split, cfg, text)
    train_tensor = torch.from_numpy(windows(split.train, cfg.max_len))
    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=cfg.bs, shuffle=True, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(TensorDataset(torch.zeros(1, dtype=torch.long)), batch_size=1)

    with tempfile.TemporaryDirectory(prefix="pl_sasrec_") as tmp_dir:
        ckpt_cb = ModelCheckpoint(dirpath=tmp_dir, monitor="val/ndcg10", mode="max", save_top_k=1, save_weights_only=True)
        early_cb = EarlyStopping(monitor="val/ndcg10", mode="max", patience=cfg.patience)
        use_cuda = torch.cuda.is_available()

        trainer = pl.Trainer(
            max_epochs=cfg.epochs,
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
    return lit.model.to("cuda" if use_cuda else "cpu"), best_val


def run_sasrec(cfg: SASRecConfig) -> dict:
    split = load(cfg.data, cfg.split)
    text = torch.from_numpy(np.load(Path(cfg.data) / "emb.npy")).float() if cfg.text else None
    model, best_val = train_sasrec(split, cfg, text)
    run_name = f"{cfg.split}_{cfg.name}"

    Path("ckpt").mkdir(exist_ok=True)
    np.save(f"ckpt/{run_name}_items.npy", model.item_vecs().detach().float().cpu().numpy()[1:])
    preds = model.recommend(split.test.hist, cfg.max_len)
    return report(
        run_name,
        preds,
        split.test,
        split.item_counts(),
        extra={"val_NDCG@10": best_val, "params": n_params(model), "args": asdict(cfg)},
    )
