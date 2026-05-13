"""Mixture of Energy-Based Experts (MoE-EBM) model.

Each expert is parameterized as a small MLP that outputs C class logits
f_k(x) in R^C. Following the energy-based view (Grathwohl et al., 2020;
Liu et al., 2020), we treat E_k(x, y) = -f_k(x)[y]; equivalently, the
free energy is F_k(x) = -logsumexp(f_k(x)). The mixture density is

    p(y | x) = sum_k g_k(x_obs) * p_k(y | x)

where g_k(x_obs) is a learned gate softmaxed over experts, conditioned
on the observed-feature mask so it can adapt to missingness patterns.

The mixture free energy is

    F(x) = -log sum_k g_k(x_obs) * exp(-F_k(x))
         = -logsumexp_k [ log g_k(x_obs) - F_k(x) ]

which we use as the per-sample OOD / abstention score: high free energy
indicates the input is unfamiliar to all experts.

Training combines a discriminative NLL on the mixture posterior with
(i) an in-distribution energy regulariser that encourages low free
energy on training data and (ii) a load-balancing term on the gate to
prevent expert collapse (Shazeer et al., 2017).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MoEBMConfig:
    d_in: int
    n_classes: int = 2
    n_experts: int = 4
    hidden: int = 128
    n_layers: int = 2
    dropout: float = 0.2
    gate_hidden: int = 64
    mask_aware: bool = True   # if True, concatenate the missingness mask
    temperature: float = 1.0  # free-energy temperature


def _mlp(d_in: int, d_hidden: int, d_out: int, n_layers: int, dropout: float) -> nn.Sequential:
    layers = []
    last = d_in
    for _ in range(n_layers):
        layers += [nn.Linear(last, d_hidden), nn.GELU(), nn.Dropout(dropout)]
        last = d_hidden
    layers.append(nn.Linear(last, d_out))
    return nn.Sequential(*layers)


class MoEBM(nn.Module):
    def __init__(self, cfg: MoEBMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_in
        d_eff = 2 * d if cfg.mask_aware else d
        self.experts = nn.ModuleList([
            _mlp(d_eff, cfg.hidden, cfg.n_classes, cfg.n_layers, cfg.dropout)
            for _ in range(cfg.n_experts)
        ])
        self.gate = _mlp(d_eff, cfg.gate_hidden, cfg.n_experts,
                         n_layers=1, dropout=cfg.dropout)
        # Reasonable init: small gate logits so the mixture starts near-uniform.
        with torch.no_grad():
            for m in self.gate.modules():
                if isinstance(m, nn.Linear):
                    m.weight.mul_(0.1)
                    if m.bias is not None:
                        m.bias.zero_()

    def _prep_input(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Replace missing values with 0 and (optionally) concatenate the mask."""
        x_obs = x * mask
        if self.cfg.mask_aware:
            return torch.cat([x_obs, mask], dim=-1)
        return x_obs

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        inp = self._prep_input(x, mask)
        expert_logits = torch.stack([e(inp) for e in self.experts], dim=1)  # B x K x C
        gate_logits = self.gate(inp)                                         # B x K
        return expert_logits, gate_logits

    def log_mixture(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return log p(y | x) of shape B x C under the soft mixture."""
        expert_logits, gate_logits = self.forward(x, mask)
        log_gate = F.log_softmax(gate_logits, dim=-1)            # B x K
        log_p_k = F.log_softmax(expert_logits, dim=-1)           # B x K x C
        log_p = torch.logsumexp(log_gate.unsqueeze(-1) + log_p_k, dim=1)  # B x C
        return log_p

    def free_energy(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mixture free energy F(x) = -log sum_k g_k(x_obs) exp(-F_k(x))."""
        T = self.cfg.temperature
        expert_logits, gate_logits = self.forward(x, mask)
        log_gate = F.log_softmax(gate_logits, dim=-1)            # B x K
        fk = -T * torch.logsumexp(expert_logits / T, dim=-1)     # B x K
        return -torch.logsumexp(log_gate - fk, dim=-1)            # B

    def gate_probs(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        _, gate_logits = self.forward(x, mask)
        return F.softmax(gate_logits, dim=-1)

    def predict_proba(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.log_mixture(x, mask).exp()


def moe_ebm_loss(
    model: MoEBM,
    x: torch.Tensor,
    mask: torch.Tensor,
    y: torch.Tensor,
    lambda_energy: float = 0.05,
    lambda_balance: float = 0.01,
    class_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    log_p = model.log_mixture(x, mask)                  # B x C
    if class_weights is not None:
        nll = F.nll_loss(log_p, y, weight=class_weights)
    else:
        nll = F.nll_loss(log_p, y)

    fe = model.free_energy(x, mask)
    energy_term = fe.mean()

    gate = model.gate_probs(x, mask)                    # B x K
    usage = gate.mean(dim=0)                            # K
    eps = 1e-9
    uniform = torch.full_like(usage, 1.0 / usage.shape[0])
    # KL(usage || uniform) — penalises collapsed experts (Shazeer et al., 2017).
    balance = (usage * (torch.log(usage + eps) - torch.log(uniform + eps))).sum()

    total = nll + lambda_energy * energy_term + lambda_balance * balance
    return total, {
        "nll": nll.detach(),
        "energy": energy_term.detach(),
        "balance": balance.detach(),
        "total": total.detach(),
    }
