"""TIGER: T5 encoder-decoder over Semantic IDs with constrained/unconstrained beam search."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from ..data.amazon import pad
from ..eval.metrics import drop_seen
from ..utils import amp

N_USER_TOKENS = 2000


class SidIndex(nn.Module):
    """Bidirectional mapping between item IDs (1..N) and packed Semantic ID prefixes."""

    def __init__(self, sids: np.ndarray | torch.Tensor):
        super().__init__()
        codes = torch.as_tensor(sids)
        self.sizes = [int(val) for val in codes.max(dim=0).values + 1]
        self.L = codes.size(1)
        self.offs = [1 + sum(self.sizes[:lvl]) for lvl in range(self.L)]
        self.vocab = 1 + sum(self.sizes)

        shifted = codes + torch.tensor(self.offs)
        tok_table = torch.cat(
            [torch.zeros(1, self.L, dtype=torch.long), shifted], dim=0
        )
        self.register_buffer("tok", tok_table)

        packed_key = torch.zeros(len(codes), dtype=torch.long)
        for lvl in range(self.L):
            packed_key = packed_key * self.sizes[lvl] + codes[:, lvl]
            self.register_buffer(f"prefix{lvl}", packed_key.unique())
        assert len(packed_key.unique()) == len(codes), "semantic IDs must be unique"
        self.register_buffer("item", packed_key.argsort() + 1)

    def find(self, level: int, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prefixes = getattr(self, f"prefix{level}")
        pos = torch.searchsorted(prefixes, key).clamp(max=len(prefixes) - 1)
        return prefixes[pos] == key, pos


class Tiger(nn.Module):
    """T5 encoder-decoder generative retriever (Rajput et al., 2023)."""

    def __init__(
        self,
        sids: np.ndarray,
        d: int = 128,
        d_kv: int = 64,
        d_ff: int = 1024,
        layers: int = 4,
        heads: int = 6,
        p: float = 0.1,
    ):
        super().__init__()
        self.ix = SidIndex(sids)
        config = T5Config(
            vocab_size=self.ix.vocab + N_USER_TOKENS,
            d_model=d,
            d_kv=d_kv,
            d_ff=d_ff,
            num_layers=layers,
            num_decoder_layers=layers,
            num_heads=heads,
            dropout_rate=p,
            feed_forward_proj="relu",
            pad_token_id=0,
            decoder_start_token_id=0,
            eos_token_id=None,
            use_cache=False,
        )
        self.t5 = T5ForConditionalGeneration(config)

    def inputs(
        self, users: torch.Tensor, hist: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        user_tok = self.ix.vocab + (users % N_USER_TOKENS)
        input_ids = torch.cat([user_tok[:, None], self.ix.tok[hist].flatten(1)], dim=1)
        attention_mask = (input_ids > 0).long()
        return input_ids, attention_mask

    def loss(
        self, users: torch.Tensor, hist: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        input_ids, attention_mask = self.inputs(users, hist)
        target_toks = self.ix.tok[target]
        decoder_input_ids = F.pad(target_toks[:, :-1], (1, 0))
        logits = self.t5(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
        ).logits
        return F.cross_entropy(logits.float().flatten(0, 1), target_toks.flatten())

    def level_logp(
        self,
        enc: torch.Tensor,
        mask: torch.Tensor,
        dec: torch.Tensor,
        level: int,
    ) -> torch.Tensor:
        logits = self.t5(
            encoder_outputs=BaseModelOutput(last_hidden_state=enc),
            attention_mask=mask,
            decoder_input_ids=dec,
        ).logits[:, -1]
        offset = self.ix.offs[level]
        size = self.ix.sizes[level]
        return logits.float().log_softmax(dim=-1)[:, offset : offset + size]

    @torch.no_grad()
    def beam(
        self,
        users: torch.Tensor,
        hist: torch.Tensor,
        B: int = 50,
        constrained: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (U, B) item IDs sorted by log-prob (0 = invalid semantic ID) and scores."""
        ix = self.ix
        input_ids, mask = self.inputs(users, hist)
        n_users, dev = len(input_ids), input_ids.device
        enc_hidden = self.t5.encoder(
            input_ids=input_ids, attention_mask=mask
        ).last_hidden_state

        dec = torch.zeros(n_users, 1, 1, dtype=torch.long, device=dev)
        scores = torch.zeros(n_users, 1, device=dev)
        keys = torch.zeros(n_users, 1, dtype=torch.long, device=dev)

        for lvl in range(ix.L):
            beam_w = dec.size(1)
            logp = self.level_logp(
                enc_hidden.repeat_interleave(beam_w, dim=0),
                mask.repeat_interleave(beam_w, dim=0),
                dec.flatten(0, 1),
                lvl,
            ).view(n_users, beam_w, -1)

            lvl_size = ix.sizes[lvl]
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

            prev_dec = dec.gather(1, parent_idx[..., None].expand(-1, -1, lvl + 1))
            dec = torch.cat([prev_dec, (code_idx + ix.offs[lvl])[..., None]], dim=-1)
            keys = cand_keys.flatten(1).gather(1, flat_idx)
            scores = top_scores

        is_valid, pos = ix.find(ix.L - 1, keys)
        items = torch.where(is_valid & scores.isfinite(), ix.item[pos], 0)
        return items, scores

    @torch.no_grad()
    def recommend(
        self,
        users: np.ndarray,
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
            u_tensor = torch.from_numpy(users[start : start + bs]).to(dev)
            with amp(dev):
                items, _ = self.beam(u_tensor, h_tensor, B, constrained)
            items_np = items.cpu().numpy()
            invalid_rates.append((items_np[:, :10] == 0).mean(axis=1))
            preds.append(drop_seen(items_np, batch_hist))
        return np.concatenate(preds, axis=0), float(
            np.concatenate(invalid_rates).mean()
        )


def examples(split) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all (history prefix, next item) training pairs."""
    flat = np.concatenate(split.train)
    starts = np.concatenate([[0], np.cumsum([len(seq) for seq in split.train])])
    target_pos = np.concatenate(
        [np.arange(a + 1, b) for a, b in zip(starts[:-1], starts[1:])]
    )
    seq_idx = np.repeat(np.arange(len(split.train)), np.maximum(np.diff(starts) - 1, 0))
    return flat, starts[seq_idx], target_pos, split.train_users[seq_idx]
