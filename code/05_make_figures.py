"""Generate figures for the paper from the raw per-seed prediction arrays.

Figures:
  paper/figures/reliability.pdf   Reliability diagrams on IID test.
  paper/figures/missingness.pdf   AUROC vs added missingness.
  paper/figures/corruption.pdf    OOD AUROC vs Gaussian noise sigma.
  paper/figures/free_energy_hist.pdf  Free-energy distributions on IID, OOD, corrupt.
  paper/figures/gate_heatmap.pdf  Per-expert mean-feature heatmap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moe_ebm.eval import reliability_curve

MODELS = ["logreg", "xgb", "mlp", "deep_ensemble", "ebm", "moe_ebm"]
LABELS = {"logreg": "LogReg", "xgb": "XGBoost", "mlp": "MLP",
          "deep_ensemble": "Deep Ensemble", "ebm": "EBM ($K{=}1$)",
          "moe_ebm": "MoE-EBM (ours)"}
COLORS = {"logreg": "#888888", "xgb": "#1f77b4", "mlp": "#9467bd",
          "deep_ensemble": "#2ca02c", "ebm": "#d62728", "moe_ebm": "#000000"}


def load_seed_preds(results_dir: Path, n_seeds: int = 5) -> list[dict]:
    out = []
    for s in range(n_seeds):
        f = results_dir / f"seed_{s}" / "preds.npz"
        if f.exists():
            out.append(dict(np.load(f)))
    return out


def fig_reliability(seeds, save: Path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6, label="perfect")
    name_to_key = {
        "logreg": "p_te_logreg",
        "xgb":    "p_te_xgb",
        "mlp":    "p_te_mlp",
        "deep_ensemble": "p_te_ens",
        "ebm":    "p_te_ebm",
        "moe_ebm": "p_te_moe",
    }
    for m in MODELS:
        ps = np.concatenate([d[name_to_key[m]] for d in seeds])
        ys = np.concatenate([d["y_test"]      for d in seeds])
        c, conf, acc, cnt = reliability_curve(ys, ps, n_bins=15)
        ax.plot(conf, acc, marker="o", lw=1.4, ms=4, color=COLORS[m], label=LABELS[m])
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Empirical mortality rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Reliability on IID test (pooled across 5 seeds)")
    fig.tight_layout()
    fig.savefig(save, bbox_inches="tight")
    plt.close(fig)


def fig_missingness(results, save: Path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    levels = sorted({k for r in results for k in r["missingness"].keys()})
    xs = [float(k.split("=")[1]) for k in levels]
    for m in MODELS:
        ys = []
        lo = []
        hi = []
        for lvl in levels:
            vals = np.array([r["missingness"][lvl][m]["auroc"] for r in results])
            ys.append(vals.mean())
            lo.append(np.percentile(vals, 2.5))
            hi.append(np.percentile(vals, 97.5))
        ax.plot(xs, ys, marker="o", color=COLORS[m], label=LABELS[m])
        ax.fill_between(xs, lo, hi, color=COLORS[m], alpha=0.15)
    ax.set_xlabel("Additional missingness probability $p_{\\mathrm{extra}}$")
    ax.set_ylabel("IID test AUROC")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Robustness to random feature dropout at test time")
    fig.tight_layout()
    fig.savefig(save, bbox_inches="tight")
    plt.close(fig)


def fig_corruption(results, save: Path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sigmas = sorted({s for r in results for s in r["shift_corrupt"].keys()},
                    key=lambda s: float(s.split("=")[1]))
    xs = [float(s.split("=")[1]) for s in sigmas]
    scores = [("logreg_entropy", "LogReg", COLORS["logreg"]),
              ("xgb_entropy",    "XGBoost", COLORS["xgb"]),
              ("mlp_freeenergy", "MLP FE",  COLORS["mlp"]),
              ("ensemble_freeenergy", "Ensemble FE", COLORS["deep_ensemble"]),
              ("ebm_freeenergy", "EBM FE",  COLORS["ebm"]),
              ("moe_freeenergy", "MoE-EBM FE", COLORS["moe_ebm"])]
    for sn, label, color in scores:
        ys = []
        lo = []
        hi = []
        for s in sigmas:
            v = np.array([r["shift_corrupt"][s][sn] for r in results])
            ys.append(v.mean())
            lo.append(np.percentile(v, 2.5))
            hi.append(np.percentile(v, 97.5))
        ax.plot(xs, ys, marker="o", color=color, label=label)
        ax.fill_between(xs, lo, hi, color=color, alpha=0.12)
    ax.axhline(0.5, color="gray", lw=0.7, ls="--", alpha=0.7)
    ax.set_xlabel("Gaussian noise scale $\\sigma$")
    ax.set_ylabel("OOD detection AUROC")
    ax.set_ylim(0.4, 1.02)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Synthetic OOD detection vs.\\ feature-noise scale")
    fig.tight_layout()
    fig.savefig(save, bbox_inches="tight")
    plt.close(fig)


def fig_selective(seeds, save: Path):
    """Risk-coverage curves: AUROC vs coverage after abstaining on highest-uncertainty."""
    from sklearn.metrics import roc_auc_score
    coverages = np.linspace(0.4, 1.0, 13)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    # MoE-EBM uses free energy; baselines use predictive entropy
    name_to_p = {
        "xgb":           "p_te_xgb",
        "mlp":           "p_te_mlp",
        "deep_ensemble": "p_te_ens",
        "ebm":           "p_te_ebm",
        "moe_ebm":       "p_te_moe",
    }
    name_to_u = {
        "xgb":           None,           # entropy of p
        "mlp":           None,
        "deep_ensemble": None,
        "ebm":           "fe_te_ebm",
        "moe_ebm":       "fe_te_moe",
    }
    label_to_show = {"xgb": "XGBoost", "mlp": "MLP",
                     "deep_ensemble": "Deep Ensemble",
                     "ebm": "EBM (free energy)",
                     "moe_ebm": "MoE-EBM (free energy)"}
    for name in name_to_p:
        ys = []
        for cov in coverages:
            aurocs = []
            for d in seeds:
                p = d[name_to_p[name]]
                y = d["y_test"]
                if name_to_u[name] is None:
                    u = -(p * np.log(p + 1e-9) + (1 - p) * np.log(1 - p + 1e-9))
                else:
                    u = d[name_to_u[name]]
                n = len(p)
                k = max(2, int(round(cov * n)))
                idx = np.argsort(u)[:k]   # most confident first
                if len(np.unique(y[idx])) < 2:
                    continue
                aurocs.append(roc_auc_score(y[idx], p[idx]))
            ys.append(np.mean(aurocs) if aurocs else np.nan)
        ax.plot(coverages, ys, marker="o", lw=1.4, ms=4,
                color=COLORS[name], label=label_to_show[name])
    ax.set_xlabel("Coverage (fraction of cohort kept after abstention)")
    ax.set_ylabel("AUROC on retained patients")
    ax.set_title("Selective prediction: AUROC vs coverage on IID test")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save, bbox_inches="tight")
    plt.close(fig)


def fig_freeenergy_hist(seeds, save: Path):
    """Show free-energy distributions for MoE-EBM on IID, OOD, and corrupt sigma=2."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    fe_id  = np.concatenate([d["fe_te_moe"]  for d in seeds])
    fe_ood = np.concatenate([d["fe_ood_moe"] for d in seeds])
    bins = np.linspace(min(fe_id.min(), fe_ood.min()),
                       max(fe_id.max(), fe_ood.max()), 60)
    ax.hist(fe_id,  bins=bins, alpha=0.55, label="IID test (1999–2010)",   color="#1f77b4", density=True)
    ax.hist(fe_ood, bins=bins, alpha=0.55, label="External (2011–2014)",   color="#ff7f0e", density=True)
    ax.set_xlabel("MoE-EBM free energy $F(x)$")
    ax.set_ylabel("Density")
    ax.set_title("MoE-EBM free-energy distributions")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save, bbox_inches="tight")
    plt.close(fig)


def fig_gate(seed0: dict, save: Path):
    """Two-panel: (left) mean gate weight per expert; (right) expert assignment vs IID test probability."""
    gate = seed0["gate_test"]
    K = gate.shape[1]
    assign = gate.argmax(axis=1)
    p_mort = seed0["p_te_moe"]
    y = seed0["y_test"]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    usage = gate.mean(axis=0)
    axes[0].bar(range(K), usage, color="#1f77b4")
    axes[0].set_xticks(range(K))
    axes[0].set_xticklabels([f"$k{{=}}{k}$" for k in range(K)])
    axes[0].set_ylabel("Mean gate weight")
    axes[0].set_title("(a) Expert utilisation")
    axes[0].set_ylim(0, 1.0)

    # Right panel: P(y=1) distribution per expert assignment
    for k in range(K):
        sel = (assign == k)
        if sel.sum() == 0:
            continue
        axes[1].hist(p_mort[sel], bins=40, alpha=0.55,
                     label=f"$k{{=}}{k}$, n={sel.sum()}, prev={y[sel].mean():.2f}")
    axes[1].set_xlabel("Predicted 5y mortality $P(y{=}1\\,|\\,x)$")
    axes[1].set_ylabel("Patient count")
    axes[1].set_title("(b) Predicted risk by argmax expert")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save, bbox_inches="tight")
    plt.close(fig)


def main(args):
    res = Path(args.results)
    figs = Path(args.figdir)
    figs.mkdir(parents=True, exist_ok=True)
    with open(res / "all_results.json") as f:
        results = json.load(f)
    seeds = load_seed_preds(res, n_seeds=len(results))

    fig_reliability(seeds, figs / "reliability.pdf")
    fig_missingness(results, figs / "missingness.pdf")
    fig_corruption(results, figs / "corruption.pdf")
    fig_freeenergy_hist(seeds, figs / "free_energy_hist.pdf")
    fig_selective(seeds, figs / "selective.pdf")
    fig_gate(seeds[0], save=figs / "gate.pdf")
    print(f"wrote figures -> {figs}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figdir", default="paper/figures")
    main(ap.parse_args())
