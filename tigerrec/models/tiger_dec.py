"""H5: decoder-only causal Transformer over Semantic IDs."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.amazon import pad
from ..eval.metrics import drop_seen
from ..utils import amp
from .sasrec import Block
from .tiger import SidIndex


class TigerDec(nn.Module):
    """Right-padded causal Transformer over concatenated Semantic IDs."""

    def __init__(
        self,
        sids: np.ndarray,
        d: int = 256,
        layers: int = 6,
        heads: int = 8,
        p: float = 0.1,
        max_len: int = 20,
    ):
        super().__init__()
        self.ix = SidIndex(sids)
        self.max_pos = (max_len + 1) * self.ix.L
        self.E = nn.Embedding(self.ix.vocab, d)
        self.P = nn.Embedding(self.max_pos, d)
        nn.init.normal_(self.E.weight, std=0.02)
        nn.init.normal_(self.P.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(d, heads, p) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.E(tok) + self.P.weight[: tok.size(1)])
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.E.weight.T

    def loss(self, seq: torch.Tensor) -> torch.Tensor:
        tok = self.ix.tok[seq].flatten(1)
        inp, target = tok[:, :-1], tok[:, 1:]
        mask = target > 0
        mask[:, : self.ix.L - 1] = False
        return F.cross_entropy(self.forward(inp)[mask].float(), target[mask])

    @torch.no_grad()
    def beam(
        self, hist: torch.Tensor, B: int = 50, constrained: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """hist: (U, H) right-padded item IDs. Returns (U, B) item IDs and log-prob scores."""
        ix = self.ix
        dev, n_users = hist.device, len(hist)
        tok_len = (hist > 0).sum(dim=1) * ix.L
        total_len = int(tok_len.max().item()) + ix.L

        buf = torch.zeros(n_users, 1, total_len, dtype=torch.long, device=dev)
        hist_tok = ix.tok[hist].flatten(1)
        copy_w = min(hist_tok.size(1), total_len)
        buf[:, 0, :copy_w] = hist_tok[:, :copy_w]

        scores = torch.zeros(n_users, 1, device=dev)
        keys = torch.zeros(n_users, 1, dtype=torch.long, device=dev)
        user_idx = torch.arange(n_users, device=dev)

        for lvl in range(ix.L):
            beam_w = buf.size(1)
            read_pos = (tok_len + lvl - 1).clamp(min=0)
            max_p = int(read_pos.max().item()) + 1
            logits = self.forward(buf[:, :, :max_p].flatten(0, 1)).view(
                n_users, beam_w, max_p, -1
            )
            step_logits = logits[
                user_idx[:, None],
                torch.arange(beam_w, device=dev)[None],
                read_pos[:, None],
            ]

            offset, lvl_size = ix.offs[lvl], ix.sizes[lvl]
            logp = step_logits.float().log_softmax(dim=-1)[
                :, :, offset : offset + lvl_size
            ]
            cand_keys = keys[..., None] * lvl_size + torch.arange(lvl_size, device=dev)
            if constrained:
                valid_prefix, _ = ix.find(lvl, cand_keys)
                logp = logp.masked_fill(~valid_prefix, -torch.inf)

            next_w = min(B, beam_w * lvl_size)
            top_scores, flat_idx = (
                (scores[..., None] + logp).flatten(1).topk(next_w, dim=1)
            )
            parent_idx = flat_idx // lvl_size
            code_idx = flat_idx % lvl_size

            buf = buf.gather(1, parent_idx[..., None].expand(-1, -1, total_len)).clone()
            write_pos = (tok_len + lvl)[:, None].expand(-1, buf.size(1))
            buf.scatter_(2, write_pos[..., None], (code_idx + offset)[..., None])
            keys = cand_keys.flatten(1).gather(1, flat_idx)
            scores = top_scores

        is_valid, pos = ix.find(ix.L - 1, keys)
        items = torch.where(is_valid & scores.isfinite(), ix.item[pos], 0)
        return items, scores

    @torch.no_grad()
    def recommend(
        self,
        hist: list[np.ndarray],
        max_len: int,
        B: int = 50,
        constrained: bool = False,
        bs: int = 256,
    ) -> tuple[np.ndarray, float]:
        self.eval()
        dev = self.ix.tok.device
        preds = []
        invalid_rates = []
        for start in range(0, len(hist), bs):
            batch_hist = hist[start : start + bs]
            h_tensor = torch.from_numpy(pad(batch_hist, max_len)).to(dev)
            with amp(dev):
                items, _ = self.beam(h_tensor, B, constrained)
            items_np = items.cpu().numpy()
            invalid_rates.append((items_np[:, :10] == 0).mean(axis=1))
            preds.append(drop_seen(items_np, batch_hist))
        return np.concatenate(preds, axis=0), float(
            np.concatenate(invalid_rates).mean()
        )
