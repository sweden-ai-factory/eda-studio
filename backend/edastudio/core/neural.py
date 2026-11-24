"""Neural models on PyTorch (CPU), imported lazily so the app starts fast.

* TabM - Gorishniy, Kotelnikov & Babenko, "TabM: Advancing tabular deep learning with parameter-efficient
  ensembling", ICLR 2025. An MLP whose linear layers are BatchEnsemble layers: one shared weight matrix plus small
  per-member adapters (r, s, bias), so k sub-models train in parallel as one network. The prediction is the mean
  over the members. Strong default for tabular regression and classification.
* TimeXer - Wang et al., "TimeXer: Empowering Transformers for time series forecasting with exogenous variables",
  NeurIPS 2024. The target's history is cut into patches (self-attention over time); every exogenous series is
  embedded as ONE variate token; a learnable global token of the target cross-attends to the variate tokens.
  Linear in the number of exogenous variables, tolerant to gaps in them.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .errors import UserError

_torch = None


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def torch_lib():
    """Import torch once, with a sensible thread count for small models."""
    global _torch
    if _torch is None:
        try:
            import torch
        except Exception as exc:  # noqa: BLE001
            raise UserError(
                "The neural-network engine (PyTorch) is not available in this installation.",
                "Gradient boosting and PLS still work. Reinstall EDA Studio to get the neural models.",
            ) from exc
        torch.set_num_threads(max(1, min(8, (os.cpu_count() or 2) - 1)))
        _torch = torch
    return _torch


def seed_all(seed: int) -> None:
    torch = torch_lib()
    torch.manual_seed(seed)
    np.random.seed(seed)


# ============================================================================= TabM
@dataclass
class TabMConfig:
    k: int = 16  # ensemble members
    width: int = 128
    n_blocks: int = 2
    dropout: float = 0.1
    lr: float = 2e-3
    weight_decay: float = 3e-4
    batch: int = 256
    max_epochs: int = 80
    patience: int = 10
    time_budget: float = 30.0  # seconds per fit
    mini: bool = True  # TabM-mini: adapter only on the input, shared hidden layers (much faster on CPU)

    def n_params(self, d_in: int, d_out: int) -> int:
        n, d = 0, d_in
        for i in range(self.n_blocks):
            n += d * self.width + self.width
            if not self.mini or i == 0:
                n += self.k * d if self.mini else self.k * (d + 2 * self.width)
            d = self.width
        return n + self.k * (self.width * d_out + d_out)


def _fast_dropout(torch):
    """nn.Dropout draws its mask with bernoulli_, which is very slow on CPU (70% of a TabM step); rand_like is not."""

    class FastDropout(torch.nn.Module):
        def __init__(self, p: float):
            super().__init__()
            self.p = float(p)

        def forward(self, x):
            if not self.training or self.p <= 0:
                return x
            return x * (torch.rand_like(x) >= self.p).to(x.dtype) * (1.0 / (1.0 - self.p))

    return FastDropout


def build_tabm(d_in: int, d_out: int, cfg: TabMConfig):
    torch = torch_lib()
    nn = torch.nn
    Dropout = _fast_dropout(torch)

    class BatchEnsembleLinear(nn.Module):
        def __init__(self, n_in: int, n_out: int, k: int, random_signs: bool):
            super().__init__()
            bound = 1 / math.sqrt(n_in)
            self.weight = nn.Parameter(torch.empty(n_in, n_out).uniform_(-bound, bound))
            # the first adapter gets random signs so the members differ from the start (TabM paper, sec. 3)
            r = torch.where(torch.rand(k, n_in) < 0.5, -1.0, 1.0) if random_signs else torch.ones(k, n_in)
            self.r = nn.Parameter(r)
            self.s = nn.Parameter(torch.ones(k, n_out))
            self.bias = nn.Parameter(torch.empty(k, n_out).uniform_(-bound, bound))

        def forward(self, x):  # (B, k, n_in) -> (B, k, n_out)
            return torch.matmul(x * self.r, self.weight) * self.s + self.bias

    class TabM(nn.Module):
        def __init__(self):
            super().__init__()
            layers: list[Any] = []
            d = d_in
            if cfg.mini:
                # TabM-mini: members differ by a multiplicative input adapter and their heads; hidden layers shared
                self.r = nn.Parameter(torch.where(torch.rand(cfg.k, d_in) < 0.5, -1.0, 1.0))
                for _ in range(cfg.n_blocks):
                    layers += [nn.Linear(d, cfg.width), nn.ReLU(), Dropout(cfg.dropout)]
                    d = cfg.width
            else:
                for i in range(cfg.n_blocks):
                    layers += [BatchEnsembleLinear(d, cfg.width, cfg.k, random_signs=(i == 0)), nn.ReLU(), Dropout(cfg.dropout)]
                    d = cfg.width
            self.body = nn.Sequential(*layers)
            bound = 1 / math.sqrt(d)
            self.head_w = nn.Parameter(torch.empty(cfg.k, d, d_out).uniform_(-bound, bound))
            self.head_b = nn.Parameter(torch.zeros(cfg.k, d_out))

        def forward(self, x):  # (B, d_in) -> (B, k, d_out): one prediction per member
            if cfg.mini:
                B = x.size(0)
                h = self.body((x.unsqueeze(1) * self.r).reshape(B * cfg.k, -1)).reshape(B, cfg.k, -1)
            else:
                h = self.body(x.unsqueeze(1).expand(-1, cfg.k, -1))
            return torch.einsum("bkw,kwo->bko", h, self.head_w) + self.head_b

    return TabM()


@dataclass
class FittedTabM:
    model: Any
    task: str  # 'regression' | 'classification'
    x_mean: np.ndarray
    x_sd: np.ndarray
    y_mean: float = 0.0
    y_sd: float = 1.0
    history: dict[str, list[float]] = field(default_factory=dict)
    best_epoch: int = 0
    epochs: int = 0

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Regression: values in original units. Classification: class probabilities (n, C)."""
        torch = torch_lib()
        Xs = (X - self.x_mean) / self.x_sd
        out = []
        self.model.eval()
        with torch.no_grad():
            for i in range(0, len(Xs), 8192):
                o = self.model(torch.as_tensor(Xs[i:i + 8192], dtype=torch.float32))
                if self.task == "regression":
                    out.append(o[..., 0].mean(1).numpy() * self.y_sd + self.y_mean)
                else:
                    out.append(torch.softmax(o, dim=-1).mean(1).numpy())
        return np.concatenate(out) if out else np.empty((0,))


def fit_tabm(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, task: str, n_classes: int,
             cfg: TabMConfig, on_epoch: Callable[[int, float, float], None] | None = None, seed: int = 0) -> FittedTabM:
    torch = torch_lib()
    F = torch.nn.functional
    seed_all(seed)
    xm = Xtr.mean(axis=0)
    xs = Xtr.std(axis=0)
    xs = np.where(xs > 1e-12, xs, 1.0)
    Xt = torch.as_tensor((Xtr - xm) / xs, dtype=torch.float32)
    Xv = torch.as_tensor((Xva - xm) / xs, dtype=torch.float32) if len(Xva) else Xt
    if task == "regression":
        ym, ysd = float(ytr.mean()), float(ytr.std()) or 1.0
        yt = torch.as_tensor((ytr - ym) / ysd, dtype=torch.float32)
        yv = torch.as_tensor((yva - ym) / ysd, dtype=torch.float32) if len(yva) else yt
        d_out = 1
    else:
        ym, ysd = 0.0, 1.0
        yt = torch.as_tensor(ytr, dtype=torch.long)
        yv = torch.as_tensor(yva, dtype=torch.long) if len(yva) else yt
        d_out = n_classes
    model = build_tabm(Xt.shape[1], d_out, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def member_loss(out, y):
        if task == "regression":
            return ((out[..., 0] - y.unsqueeze(1)) ** 2).mean()
        return F.cross_entropy(out.reshape(-1, d_out), y.repeat_interleave(cfg.k))

    def ensemble_loss(X, y) -> float:  # the loss of the averaged prediction (what is used later)
        model.eval()
        tot, n = 0.0, len(X)
        with torch.no_grad():
            for i in range(0, n, 8192):
                o = model(X[i:i + 8192])
                if task == "regression":
                    tot += float(((o[..., 0].mean(1) - y[i:i + 8192]) ** 2).sum())
                else:
                    p = torch.softmax(o, dim=-1).mean(1).clamp_min(1e-7)
                    tot += float(F.nll_loss(p.log(), y[i:i + 8192], reduction="sum"))
        return tot / max(n, 1)

    n = len(Xt)
    bs = int(min(cfg.batch, max(32, n // 4)))
    best, best_state, bad, best_epoch = math.inf, None, 0, 0
    hist: dict[str, list[float]] = {"train": [], "val": []}
    t0 = time.time()
    epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = member_loss(model(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        val = ensemble_loss(Xv, yv)
        hist["train"].append(tot / n)
        hist["val"].append(val)
        if val < best - 1e-7:
            best, best_state, bad, best_epoch = val, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            bad += 1
        if on_epoch is not None:
            on_epoch(epoch, tot / n, val)
        if bad >= cfg.patience or time.time() - t0 > cfg.time_budget:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return FittedTabM(model=model, task=task, x_mean=xm, x_sd=xs, y_mean=ym, y_sd=ysd, history=hist, best_epoch=best_epoch, epochs=epoch)


# ============================================================================= TimeXer
@dataclass
class TimeXerConfig:
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 128
    dropout: float = 0.1
    patch: int = 24
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 128
    max_epochs: int = 30
    patience: int = 5
    time_budget: float = 120.0


def build_timexer(lookback: int, horizon: int, n_exo: int, use_endo: bool, cfg: TimeXerConfig):
    torch = torch_lib()
    nn = torch.nn
    Dropout = _fast_dropout(torch)
    d = cfg.d_model

    class Block(nn.Module):
        """Self-attention over [target patches + global token], cross-attention global token -> variate tokens, FFN."""

        def __init__(self):
            super().__init__()
            self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
            self.self_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
            self.cross_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
            self.ff = nn.Sequential(nn.Linear(d, cfg.d_ff), nn.GELU(), Dropout(cfg.dropout), nn.Linear(cfg.d_ff, d))
            self.drop = Dropout(cfg.dropout)

        def forward(self, tok, exo):
            w = None
            if tok.size(1) > 1:
                h = self.n1(tok)
                tok = tok + self.drop(self.self_attn(h, h, h, need_weights=False)[0])
            if exo is not None:
                g = tok[:, -1:, :]
                a, w = self.cross_attn(self.n2(g), exo, exo, need_weights=True, average_attn_weights=True)
                tok = torch.cat([tok[:, :-1, :], g + self.drop(a)], dim=1)
            tok = tok + self.drop(self.ff(self.n3(tok)))
            return tok, w

    class TimeXer(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_endo = use_endo
            self.n_patch = max(1, lookback // cfg.patch) if use_endo else 0
            if use_endo:
                self.patch_emb = nn.Linear(cfg.patch, d)
                self.pos = nn.Parameter(torch.randn(1, self.n_patch, d) * 0.02)
            self.glb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.n_exo = n_exo
            if n_exo:
                self.exo_emb = nn.Linear(lookback, d)
                self.var_emb = nn.Parameter(torch.randn(1, n_exo, d) * 0.02)
                self.exo_norm = nn.LayerNorm(d)
            self.blocks = nn.ModuleList(Block() for _ in range(cfg.n_layers))
            self.norm = nn.LayerNorm(d)
            n_tok = self.n_patch + 1
            self.head = nn.Sequential(nn.Flatten(), Dropout(cfg.dropout), nn.Linear(n_tok * d, horizon))

        def forward(self, endo, exo):
            """endo: (B, L) scaled target history (or None); exo: (B, L, C). Returns (B, H), [attention per layer (B, C)]."""
            B = exo.size(0) if exo is not None else endo.size(0)
            parts = []
            if self.use_endo:
                p = endo[:, -self.n_patch * cfg.patch:].reshape(B, self.n_patch, cfg.patch)
                parts.append(self.patch_emb(p) + self.pos)
            parts.append(self.glb.expand(B, -1, -1))
            tok = torch.cat(parts, dim=1)
            e = self.exo_norm(self.exo_emb(exo.transpose(1, 2)) + self.var_emb) if self.n_exo else None
            attn = []
            for blk in self.blocks:
                tok, w = blk(tok, e)
                if w is not None:
                    attn.append(w[:, 0, :])
            return self.head(self.norm(tok)), attn

    return TimeXer()


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))
