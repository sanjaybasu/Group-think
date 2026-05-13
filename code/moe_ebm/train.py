"""Training loops for MoE-EBM and neural baselines."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .model import MoEBM, MoEBMConfig, moe_ebm_loss


@dataclass
class TrainConfig:
    n_epochs: int = 60
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-5
    lambda_energy: float = 0.05
    lambda_balance: float = 0.01
    patience: int = 8
    class_balance: bool = True
    verbose: bool = False


def _class_weights(y: torch.Tensor, n_classes: int = 2) -> torch.Tensor:
    counts = torch.bincount(y, minlength=n_classes).float().clamp(min=1.0)
    inv = counts.sum() / (n_classes * counts)
    return inv


def train_moe_ebm(
    model: MoEBM,
    data: dict,
    cfg: TrainConfig = TrainConfig(),
    device: str = "cpu",
):
    Xtr, Mtr, ytr = data["train"]
    Xva, Mva, yva = data["val"]
    model.to(device)

    cw = _class_weights(ytr).to(device) if cfg.class_balance else None

    ds = TensorDataset(Xtr, Mtr, ytr)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val = float("inf")
    best_state = None
    patience_left = cfg.patience
    history = []
    for ep in range(1, cfg.n_epochs + 1):
        model.train()
        ep_losses = []
        for xb, mb, yb in loader:
            opt.zero_grad()
            loss, info = moe_ebm_loss(
                model, xb, mb, yb,
                lambda_energy=cfg.lambda_energy,
                lambda_balance=cfg.lambda_balance,
                class_weights=cw,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_losses.append({k: float(v) for k, v in info.items()})
        model.eval()
        with torch.no_grad():
            log_p_va = model.log_mixture(Xva, Mva)
            val_nll = F.nll_loss(log_p_va, yva).item()
        history.append({"epoch": ep, "val_nll": val_nll,
                        "train_nll": float(np.mean([d["nll"] for d in ep_losses]))})
        if cfg.verbose:
            print(f"  ep {ep:03d}  train_nll={history[-1]['train_nll']:.4f}  val_nll={val_nll:.4f}")
        if val_nll < best_val - 1e-4:
            best_val = val_nll
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_left = cfg.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# ---------------------------------------------------------------------------
# Plain MLP baseline (and ensemble) with the same mask-aware input.

class MLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 128, n_classes: int = 2,
                 n_layers: int = 2, dropout: float = 0.2, mask_aware: bool = True):
        super().__init__()
        self.mask_aware = mask_aware
        d = 2 * d_in if mask_aware else d_in
        layers = []
        last = d
        for _ in range(n_layers):
            layers += [nn.Linear(last, hidden), nn.GELU(), nn.Dropout(dropout)]
            last = hidden
        layers.append(nn.Linear(last, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x, mask):
        inp = torch.cat([x * mask, mask], dim=-1) if self.mask_aware else x * mask
        return self.net(inp)

    def log_mixture(self, x, mask):
        return F.log_softmax(self.forward(x, mask), dim=-1)

    def free_energy(self, x, mask, T: float = 1.0):
        return -T * torch.logsumexp(self.forward(x, mask) / T, dim=-1)


def train_mlp(
    model: MLP,
    data: dict,
    cfg: TrainConfig = TrainConfig(),
    device: str = "cpu",
):
    Xtr, Mtr, ytr = data["train"]
    Xva, Mva, yva = data["val"]
    model.to(device)
    cw = _class_weights(ytr).to(device) if cfg.class_balance else None
    ds = TensorDataset(Xtr, Mtr, ytr)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best = float("inf")
    best_state = None
    patience_left = cfg.patience
    for ep in range(1, cfg.n_epochs + 1):
        model.train()
        for xb, mb, yb in loader:
            opt.zero_grad()
            logits = model(xb, mb)
            loss = F.cross_entropy(logits, yb, weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val_nll = F.cross_entropy(model(Xva, Mva), yva).item()
        if val_nll < best - 1e-4:
            best = val_nll
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_left = cfg.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def deep_ensemble_train(
    n_members: int, d_in: int, data: dict, cfg: TrainConfig, device: str = "cpu",
    hidden: int = 128, n_layers: int = 2, dropout: float = 0.2,
    base_seed: int = 0,
) -> list[MLP]:
    members = []
    for k in range(n_members):
        torch.manual_seed(base_seed + 1000 * k)
        np.random.seed(base_seed + 1000 * k)
        m = MLP(d_in, hidden=hidden, n_layers=n_layers, dropout=dropout, mask_aware=True)
        members.append(train_mlp(m, data, cfg, device))
    return members


def ensemble_predict_proba(members: list[MLP], X, M) -> np.ndarray:
    probs = []
    for m in members:
        m.eval()
        with torch.no_grad():
            p = F.softmax(m(X, M), dim=-1).cpu().numpy()
        probs.append(p)
    return np.mean(np.stack(probs, axis=0), axis=0)


def ensemble_free_energy(members: list[MLP], X, M, T: float = 1.0) -> np.ndarray:
    """Average free energy across ensemble (lower = more confident)."""
    fes = []
    for m in members:
        m.eval()
        with torch.no_grad():
            fe = m.free_energy(X, M, T=T).cpu().numpy()
        fes.append(fe)
    return np.mean(np.stack(fes, axis=0), axis=0)


def ensemble_disagreement(members: list[MLP], X, M) -> np.ndarray:
    """Mutual-information-style disagreement: H[mean(p)] - mean(H[p_k])."""
    probs = []
    for m in members:
        m.eval()
        with torch.no_grad():
            p = F.softmax(m(X, M), dim=-1).cpu().numpy()
        probs.append(p)
    P = np.stack(probs, axis=0)
    p_bar = P.mean(axis=0)
    H_mean = -(p_bar * np.log(p_bar + 1e-9)).sum(axis=-1)
    H_each = -(P * np.log(P + 1e-9)).sum(axis=-1).mean(axis=0)
    return H_mean - H_each
