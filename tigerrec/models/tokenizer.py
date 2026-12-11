"""Semantic ID tokenizers: RQ-VAE with dead-code revival, RQ-KMeans, and collision disambiguation."""

import numpy as np
import torch
import torch.nn as nn


def nearest(
    x: torch.Tensor, centroids: torch.Tensor, chunk: int = 65536
) -> torch.Tensor:
    return torch.cat(
        [torch.cdist(batch, centroids).argmin(dim=1) for batch in x.split(chunk)]
    )


def kmeans(x: torch.Tensor, k: int, iters: int = 50) -> torch.Tensor:
    centroids = x[torch.randperm(len(x), device=x.device)[:k]].clone()
    if len(centroids) < k:
        pad_n = k - len(centroids)
        extra = centroids[torch.randint(len(centroids), (pad_n,), device=x.device)]
        extra = extra + 1e-4 * torch.randn(pad_n, x.size(1), device=x.device)
        centroids = torch.cat([centroids, extra], dim=0)

    for _ in range(iters):
        assign = nearest(x, centroids)
        counts = torch.bincount(assign, minlength=k)
        sums = torch.zeros_like(centroids).index_add_(0, assign, x)
        centroids = sums / counts.clamp(min=1)[:, None]
        empty = counts == 0
        if empty.any():
            farthest = (
                (x - centroids[assign]).pow(2).sum(dim=1).topk(int(empty.sum())).indices
            )
            centroids[empty] = x[farthest]
    return centroids


def rq_kmeans(
    x: torch.Tensor, levels: int, k: int
) -> tuple[torch.Tensor, dict[str, float]]:
    residual = x
    code_levels = []
    for _ in range(levels):
        centroids = kmeans(residual, k)
        assign = nearest(residual, centroids)
        code_levels.append(assign)
        residual = residual - centroids[assign]
    recon_mse = residual.pow(2).sum(dim=1).mean().item()
    return torch.stack(code_levels, dim=1), {"recon_mse": recon_mse}


def _build_mlp(dims: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for in_dim, out_dim in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(in_dim, out_dim))
        layers.append(nn.ReLU())
    layers.pop()
    return nn.Sequential(*layers)


class RQVAE(nn.Module):
    """Residual Quantized Variational Autoencoder (Rajput et al., 2023)."""

    def __init__(
        self,
        d_in: int,
        levels: int = 3,
        k: int = 256,
        hidden: tuple[int, ...] = (512, 256, 128),
        latent: int = 32,
        beta: float = 0.25,
    ):
        super().__init__()
        dims = [d_in, *hidden, latent]
        self.enc = _build_mlp(dims)
        self.dec = _build_mlp(dims[::-1])
        self.beta = beta
        self.books = nn.ParameterList(
            nn.Parameter(torch.randn(k, latent)) for _ in range(levels)
        )

    @torch.no_grad()
    def init_books(self, x: torch.Tensor) -> None:
        residual = self.enc(x)
        for book in self.books:
            book.copy_(kmeans(residual, len(book)))
            residual = residual - book[nearest(residual, book)]

    @torch.no_grad()
    def revive_dead_codes(self, x: torch.Tensor) -> None:
        residual = self.enc(x)
        for book in self.books:
            assign = nearest(residual, book)
            counts = torch.bincount(assign, minlength=len(book))
            dead = counts == 0
            if dead.any():
                n_dead = int(dead.sum().item())
                farthest = (
                    (residual - book[assign]).pow(2).sum(dim=1).topk(n_dead).indices
                )
                book[dead] = residual[farthest] + 1e-4 * torch.randn(
                    n_dead, book.size(1), device=book.device
                )
            residual = residual - book[nearest(residual, book)]

    def quantize(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = z
        quantized = torch.zeros_like(z)
        code_levels = []
        vq_loss = z.new_zeros(())
        for book in self.books:
            assign = nearest(residual.detach(), book.detach())
            emb = book[assign]
            codebook_loss = (residual.detach() - emb).pow(2).sum(dim=1).mean()
            commit_loss = (residual - emb.detach()).pow(2).sum(dim=1).mean()
            vq_loss = vq_loss + codebook_loss + self.beta * commit_loss
            quantized = quantized + emb
            residual = residual - emb.detach()
            code_levels.append(assign)
        ste = z + (quantized - z).detach()
        return ste, torch.stack(code_levels, dim=1), vq_loss

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_q, codes, vq_loss = self.quantize(self.enc(x))
        recon_loss = (self.dec(z_q) - x).pow(2).sum(dim=1).mean()
        return recon_loss + vq_loss, recon_loss, codes


def usage(codes: np.ndarray, k: int) -> list[float]:
    return [
        round(len(np.unique(codes[:, lvl])) / k, 3) for lvl in range(codes.shape[1])
    ]


def rq_vae(
    x: torch.Tensor,
    levels: int,
    k: int,
    epochs: int = 3000,
    bs: int = 1024,
    lr: float = 5e-4,
    opt_name: str = "adamw",
) -> tuple[torch.Tensor, dict[str, float]]:
    model = RQVAE(x.size(1), levels, k).to(x.device)
    init_idx = torch.randperm(len(x), device=x.device)[:20480]
    model.init_books(x[init_idx])
    if opt_name == "adagrad":
        optimizer = torch.optim.Adagrad(model.parameters(), lr=lr, initial_accumulator_value=0.1)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    log_every = max(1, epochs // 10)
    revive_until = int(0.8 * epochs)
    for epoch in range(epochs):
        for batch_idx in torch.randperm(len(x), device=x.device).split(bs):
            loss, _, _ = model(x[batch_idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if opt_name == "adagrad":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if epoch > 0 and epoch <= revive_until and epoch % 50 == 0:
            model.revive_dead_codes(x[torch.randperm(len(x), device=x.device)[:20480]])
        if epoch % log_every == 0 or epoch == epochs - 1:
            with torch.no_grad():
                _, recon, codes = model(x)
            print(
                f"rqvae ep {epoch} recon {recon.item():.4f} usage",
                usage(codes.cpu().numpy(), k),
                flush=True,
            )

    with torch.no_grad():
        _, recon, codes = model(x)
    return codes, {"recon_mse": recon.item()}


def add_collision_token(
    codes: np.ndarray, order: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Append a disambiguation index within each colliding code group (smaller order -> smaller token)."""
    _, group_ids = np.unique(codes, axis=0, return_inverse=True)
    group_ids = group_ids.ravel()
    sort_idx = np.lexsort((order, group_ids))
    sorted_groups = group_ids[sort_idx]
    group_starts = np.r_[True, sorted_groups[1:] != sorted_groups[:-1]]
    first_pos = np.maximum.accumulate(
        np.where(group_starts, np.arange(len(sorted_groups)), 0)
    )
    collision_tok = np.empty(len(sorted_groups), dtype=np.int64)
    collision_tok[sort_idx] = np.arange(len(sorted_groups)) - first_pos
    return np.concatenate([codes, collision_tok[:, None]], axis=1), np.bincount(
        group_ids
    )
