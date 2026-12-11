"""SASRec sequential recommender model and window slicing."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.amazon import pad


class Block(nn.Module):
    """Pre-norm causal Transformer block."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        qkv = self.qkv(self.norm1(x)).view(batch_size, seq_len, 3, self.n_heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.attn_drop(
            self.out_proj(attn.transpose(1, 2).reshape(batch_size, seq_len, d_model))
        )
        return x + self.ffn(self.norm2(x))


class SASRec(nn.Module):
    """Right-padded causal Transformer; real positions never attend to right padding."""

    def __init__(
        self,
        n_items: int,
        d: int = 64,
        layers: int = 2,
        heads: int = 2,
        p: float = 0.3,
        max_len: int = 20,
        text: torch.Tensor | None = None,
    ):
        super().__init__()
        self.E = nn.Embedding(n_items + 1, d)
        self.P = nn.Embedding(max_len, d)
        nn.init.normal_(self.E.weight, std=0.02)
        nn.init.normal_(self.P.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(d, heads, p) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)
        self.proj: nn.Linear | None = None
        if text is not None:
            padded_text = torch.cat([torch.zeros(1, text.shape[1]), text], dim=0)
            self.register_buffer("text", padded_text, persistent=False)
            self.proj = nn.Linear(text.shape[1], d, bias=False)
            nn.init.normal_(self.proj.weight, std=0.02)

    def item_vecs(self, idx: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.E.weight if idx is None else self.E(idx)
        if self.proj is not None:
            txt = self.text if idx is None else self.text[idx]
            emb = emb + self.proj(txt)
        return emb

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.item_vecs(seq) + self.P.weight[: seq.size(1)])
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def loss(self, seq: torch.Tensor, n_neg: int = 0) -> torch.Tensor:
        inp, target = seq[:, :-1], seq[:, 1:]
        valid_mask = target > 0
        hidden = self.encode(inp)[valid_mask]
        pos_items = target[valid_mask]

        if n_neg == 0:
            logits = hidden @ self.item_vecs().T
            logits[:, 0] = -torch.inf
            return F.cross_entropy(logits.float(), pos_items)

        neg_items = torch.randint(1, self.E.num_embeddings, (n_neg,), device=seq.device)
        pos_scores = (hidden * self.item_vecs(pos_items)).sum(dim=-1, keepdim=True)
        neg_scores = hidden @ self.item_vecs(neg_items).T
        neg_scores = neg_scores.masked_fill(
            neg_items[None] == pos_items[:, None], -torch.inf
        )
        logits = torch.cat([pos_scores, neg_scores], dim=1)
        return F.cross_entropy(logits.float(), torch.zeros_like(pos_items))

    @torch.no_grad()
    def recommend(
        self, hist: list[np.ndarray], max_len: int, k: int = 10, bs: int = 1024
    ) -> np.ndarray:
        self.eval()
        dev = self.E.weight.device
        all_item_vecs = self.item_vecs()
        preds = []
        for start in range(0, len(hist), bs):
            batch_hist = hist[start : start + bs]
            seq = torch.from_numpy(pad(batch_hist, max_len)).to(dev)
            last_idx = (seq > 0).sum(dim=1) - 1
            user_repr = self.encode(seq)[
                torch.arange(len(batch_hist), device=dev), last_idx
            ]
            scores = user_repr @ all_item_vecs.T
            scores[:, 0] = -torch.inf
            row_idx = torch.from_numpy(
                np.repeat(np.arange(len(batch_hist)), [len(h) for h in batch_hist])
            ).to(dev)
            seen_items = torch.from_numpy(np.concatenate(batch_hist)).to(dev)
            scores[row_idx, seen_items] = -torch.inf
            preds.append(scores.topk(k).indices.cpu().numpy())
        return np.concatenate(preds, axis=0)


def windows(seqs: list[np.ndarray], max_len: int) -> np.ndarray:
    """Slice long histories into length (max_len + 1) windows so every transition appears once."""
    sliced = []
    for seq in seqs:
        end = len(seq)
        while end >= 2:
            sliced.append(seq[max(0, end - max_len - 1) : end])
            end -= max_len
    return pad(sliced, max_len + 1)
