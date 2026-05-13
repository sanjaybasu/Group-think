"""Run all experiments and dump JSON results.

Models compared (each evaluated with mask-aware inputs over the same feature
matrix and identical train/val/test/OOD splits):

  - logreg           : Logistic regression on imputed-by-mean features
  - xgb              : XGBoost (handles NaN natively)
  - mlp              : Single MLP with mask-aware inputs
  - deep_ensemble    : 5-member MLP ensemble
  - ebm              : Single energy-based classifier (K=1 MoEBM)
  - moe_ebm          : Our Mixture of Energy-Based Experts (K=4)

For each, we record probability predictions on (test_iid, ood_2011_2014)
and uncertainty / OOD scores for selective-prediction and shift detection.
Robustness to extra missingness is measured by re-masking the iid test set.

Results are written as JSON to results/<seed>/raw.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

from moe_ebm.data import make_split, to_torch, apply_extra_missingness
from moe_ebm.model import MoEBM, MoEBMConfig
from moe_ebm.train import (
    MLP, TrainConfig, train_mlp, train_moe_ebm,
    deep_ensemble_train, ensemble_predict_proba,
    ensemble_disagreement, ensemble_free_energy,
)
from moe_ebm.eval import metrics_with_ci, ood_detection_auroc, selective_accuracy
from moe_ebm.calib import fit_temperature, apply_temperature


def predictive_entropy(p: np.ndarray) -> np.ndarray:
    eps = 1e-9
    return -(p * np.log(p + eps) + (1 - p) * np.log(1 - p + eps))


def numpy_to_torch_dict(split, device="cpu"):
    return to_torch(split, device=device)


def fit_logreg(split):
    imp = SimpleImputer(strategy="mean")
    Xtr_imp = imp.fit_transform(split.X_train)
    Xte_imp = imp.transform(split.X_test)
    Xood_imp = imp.transform(split.X_ood)
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    clf.fit(Xtr_imp, split.y_train)
    p_te = clf.predict_proba(Xte_imp)[:, 1]
    p_ood = clf.predict_proba(Xood_imp)[:, 1]
    return p_te, p_ood, clf, imp


def fit_xgb(split):
    # XGBoost handles NaN natively. We pass *unmasked* features (with NaN where missing).
    Xtr = np.where(split.M_train > 0, split.X_train, np.nan)
    Xte = np.where(split.M_test  > 0, split.X_test,  np.nan)
    Xood = np.where(split.M_ood  > 0, split.X_ood,  np.nan)
    pos = float((split.y_train == 1).sum())
    neg = float((split.y_train == 0).sum())
    spw = (neg / max(pos, 1.0))
    clf = XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
        scale_pos_weight=spw, n_jobs=4, eval_metric="logloss",
        tree_method="hist", random_state=0,
    )
    clf.fit(Xtr, split.y_train,
            eval_set=[(np.where(split.M_val > 0, split.X_val, np.nan), split.y_val)],
            verbose=False)
    p_te = clf.predict_proba(Xte)[:, 1]
    p_ood = clf.predict_proba(Xood)[:, 1]
    return p_te, p_ood, clf


def predict_torch_classifier(model, X, M):
    model.eval()
    with torch.no_grad():
        log_p = model.log_mixture(X, M)
        p = log_p.exp().cpu().numpy()
        fe = model.free_energy(X, M).cpu().numpy()
    return p, fe


def predict_mlp(model, X, M):
    model.eval()
    with torch.no_grad():
        logits = model(X, M)
        p = F.softmax(logits, dim=-1).cpu().numpy()
        fe = (-torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return p, fe


def _predict_logreg(lr_clf, lr_imp, split, X=None, M=None):
    if X is None:
        X = split.X_test; M = split.M_test
    Ximp = np.where(M > 0, X, 0.0)
    return lr_clf.predict_proba(Ximp)[:, 1]


def _val_preds_for_calib(lr_clf, xgb_clf, mlp_model, ens, ebm_model, moe_model,
                         split, data):
    """Return p(y=1) on the validation set for each model (for temperature fit)."""
    Xva, Mva, _ = data["val"]
    # logreg
    p_val_lr = _predict_logreg(lr_clf, None, split, X=split.X_val, M=split.M_val)
    # xgb
    Xva_xgb = np.where(split.M_val > 0, split.X_val, np.nan)
    p_val_xgb = xgb_clf.predict_proba(Xva_xgb)[:, 1]
    # mlp / ensemble / ebm / moe
    p_val_mlp, _ = predict_mlp(mlp_model, Xva, Mva)
    p_val_ens = ensemble_predict_proba(ens, Xva, Mva)
    p_val_ebm, _ = predict_torch_classifier(ebm_model, Xva, Mva)
    p_val_moe, _ = predict_torch_classifier(moe_model, Xva, Mva)
    return {
        "logreg":        (p_val_lr,            split.y_val),
        "xgb":           (p_val_xgb,           split.y_val),
        "mlp":           (p_val_mlp[:, 1],     split.y_val),
        "deep_ensemble": (p_val_ens[:, 1],     split.y_val),
        "ebm":           (p_val_ebm[:, 1],     split.y_val),
        "moe_ebm":       (p_val_moe[:, 1],     split.y_val),
    }


def run_seed(df: pd.DataFrame, seed: int, outdir: Path,
             missing_levels=(0.0, 0.3, 0.5, 0.7),
             noise_levels=(0.0, 0.5, 1.0, 2.0, 4.0)) -> dict:
    print(f"\n==================== SEED {seed} ====================")
    torch.manual_seed(seed)
    np.random.seed(seed)

    split = make_split(df, seed=seed)
    print(f"train={len(split.y_train)}  val={len(split.y_val)}  "
          f"test={len(split.y_test)}  ood={len(split.y_ood)}")
    print(f"prev(train)={split.y_train.mean():.4f}  prev(test)={split.y_test.mean():.4f}  "
          f"prev(ood)={split.y_ood.mean():.4f}")

    device = "cpu"
    d_in = split.X_train.shape[1]
    data = numpy_to_torch_dict(split, device=device)

    results = {"seed": int(seed), "models": {}, "models_calibrated": {},
               "shift": {}, "shift_corrupt": {}, "ood_detection": {},
               "missingness": {}, "expert_analysis": {}, "temperatures": {}}

    # ---- 1) Logistic regression --------------------------------------------
    print("  [logreg]")
    t0 = time.time()
    p_te, p_ood, lr_clf, lr_imp = fit_logreg(split)
    # OOD scores for LR / XGB use predictive entropy
    s_te = predictive_entropy(p_te)
    s_ood = predictive_entropy(p_ood)
    results["models"]["logreg"] = {
        "iid": metrics_with_ci(split.y_test, p_te, seed=seed),
        "ood": metrics_with_ci(split.y_ood,  p_ood, seed=seed),
        "selective_iid": selective_accuracy(split.y_test, p_te, s_te),
        "time_s": time.time() - t0,
    }

    # ---- 2) XGBoost --------------------------------------------------------
    print("  [xgb]")
    t0 = time.time()
    p_te_xgb, p_ood_xgb, xgb_clf = fit_xgb(split)
    s_te_xgb = predictive_entropy(p_te_xgb)
    results["models"]["xgb"] = {
        "iid": metrics_with_ci(split.y_test, p_te_xgb, seed=seed),
        "ood": metrics_with_ci(split.y_ood,  p_ood_xgb, seed=seed),
        "selective_iid": selective_accuracy(split.y_test, p_te_xgb, s_te_xgb),
        "time_s": time.time() - t0,
    }

    # ---- 3) Single MLP -----------------------------------------------------
    print("  [mlp]")
    t0 = time.time()
    mlp_model = MLP(d_in, hidden=128, n_layers=2, dropout=0.2, mask_aware=True)
    train_mlp(mlp_model, data, TrainConfig(n_epochs=80, patience=10))
    Xte, Mte, _ = data["test"]
    Xoo, Moo, _ = data["ood"]
    p_te_mlp_full, fe_te_mlp = predict_mlp(mlp_model, Xte, Mte)
    p_ood_mlp_full, fe_ood_mlp = predict_mlp(mlp_model, Xoo, Moo)
    p_te_mlp = p_te_mlp_full[:, 1]
    p_ood_mlp = p_ood_mlp_full[:, 1]
    s_te_mlp = predictive_entropy(p_te_mlp)
    results["models"]["mlp"] = {
        "iid": metrics_with_ci(split.y_test, p_te_mlp, seed=seed),
        "ood": metrics_with_ci(split.y_ood,  p_ood_mlp, seed=seed),
        "selective_iid": selective_accuracy(split.y_test, p_te_mlp, s_te_mlp),
        "time_s": time.time() - t0,
    }

    # ---- 4) Deep Ensemble --------------------------------------------------
    print("  [deep_ensemble]")
    t0 = time.time()
    ens = deep_ensemble_train(
        n_members=5, d_in=d_in, data=data, cfg=TrainConfig(n_epochs=60, patience=8),
        device=device, hidden=128, n_layers=2, dropout=0.2, base_seed=seed,
    )
    p_te_ens_full = ensemble_predict_proba(ens, Xte, Mte)
    p_ood_ens_full = ensemble_predict_proba(ens, Xoo, Moo)
    p_te_ens = p_te_ens_full[:, 1]
    p_ood_ens = p_ood_ens_full[:, 1]
    # Uncertainty: ensemble disagreement (mutual information)
    s_te_ens = ensemble_disagreement(ens, Xte, Mte) + predictive_entropy(p_te_ens)
    s_ood_ens_fe = ensemble_free_energy(ens, Xoo, Moo)
    s_te_ens_fe  = ensemble_free_energy(ens, Xte, Mte)
    results["models"]["deep_ensemble"] = {
        "iid": metrics_with_ci(split.y_test, p_te_ens, seed=seed),
        "ood": metrics_with_ci(split.y_ood,  p_ood_ens, seed=seed),
        "selective_iid": selective_accuracy(split.y_test, p_te_ens, s_te_ens),
        "time_s": time.time() - t0,
    }

    # ---- 5) Single EBM (K=1) -----------------------------------------------
    print("  [ebm]")
    t0 = time.time()
    ebm_model = MoEBM(MoEBMConfig(d_in=d_in, n_experts=1, hidden=128, n_layers=2, dropout=0.2))
    train_moe_ebm(ebm_model, data, TrainConfig(n_epochs=80, patience=10))
    p_te_ebm_full, fe_te_ebm = predict_torch_classifier(ebm_model, Xte, Mte)
    p_ood_ebm_full, fe_ood_ebm = predict_torch_classifier(ebm_model, Xoo, Moo)
    p_te_ebm = p_te_ebm_full[:, 1]
    p_ood_ebm = p_ood_ebm_full[:, 1]
    results["models"]["ebm"] = {
        "iid": metrics_with_ci(split.y_test, p_te_ebm, seed=seed),
        "ood": metrics_with_ci(split.y_ood,  p_ood_ebm, seed=seed),
        "selective_iid": selective_accuracy(split.y_test, p_te_ebm, fe_te_ebm),
        "time_s": time.time() - t0,
    }

    # ---- 6) MoE-EBM (ours) -------------------------------------------------
    print("  [moe_ebm]")
    t0 = time.time()
    moe_model = MoEBM(MoEBMConfig(d_in=d_in, n_experts=4, hidden=128, n_layers=2, dropout=0.2))
    train_moe_ebm(moe_model, data, TrainConfig(n_epochs=80, patience=10))
    p_te_moe_full, fe_te_moe = predict_torch_classifier(moe_model, Xte, Mte)
    p_ood_moe_full, fe_ood_moe = predict_torch_classifier(moe_model, Xoo, Moo)
    p_te_moe = p_te_moe_full[:, 1]
    p_ood_moe = p_ood_moe_full[:, 1]
    results["models"]["moe_ebm"] = {
        "iid": metrics_with_ci(split.y_test, p_te_moe, seed=seed),
        "ood": metrics_with_ci(split.y_ood,  p_ood_moe, seed=seed),
        "selective_iid": selective_accuracy(split.y_test, p_te_moe, fe_te_moe),
        "time_s": time.time() - t0,
    }

    # ---- Distribution-shift detection (IID-test vs OOD-cycles) -------------
    # For each model, see how well its uncertainty score separates the two.
    print("  [shift detection]")
    shift = {}
    shift["mlp_entropy"]      = ood_detection_auroc(predictive_entropy(p_te_mlp),
                                                    predictive_entropy(p_ood_mlp))
    shift["mlp_freeenergy"]   = ood_detection_auroc(fe_te_mlp, fe_ood_mlp)
    shift["ensemble_mi"]      = ood_detection_auroc(
        ensemble_disagreement(ens, Xte, Mte), ensemble_disagreement(ens, Xoo, Moo))
    shift["ensemble_freeenergy"] = ood_detection_auroc(s_te_ens_fe, s_ood_ens_fe)
    shift["xgb_entropy"]      = ood_detection_auroc(s_te_xgb, predictive_entropy(p_ood_xgb))
    shift["ebm_freeenergy"]   = ood_detection_auroc(fe_te_ebm, fe_ood_ebm)
    shift["moe_freeenergy"]   = ood_detection_auroc(fe_te_moe, fe_ood_moe)
    results["shift"] = shift

    # ---- Robustness to extra missingness on IID test -----------------------
    print("  [missingness robustness]")
    rng = np.random.default_rng(seed)
    miss = {}
    for p_extra in missing_levels:
        Xte_m, Mte_m = apply_extra_missingness(split.X_test, split.M_test, p_extra, rng)
        Xte_m_t = torch.as_tensor(Xte_m, dtype=torch.float32)
        Mte_m_t = torch.as_tensor(Mte_m, dtype=torch.float32)
        # XGBoost
        Xte_xgb = np.where(Mte_m > 0, Xte_m, np.nan)
        p_te_xgb_m = xgb_clf.predict_proba(Xte_xgb)[:, 1]
        # MLP
        p_te_mlp_m, _ = predict_mlp(mlp_model, Xte_m_t, Mte_m_t)
        p_te_mlp_m = p_te_mlp_m[:, 1]
        # Ensemble
        p_te_ens_m = ensemble_predict_proba(ens, Xte_m_t, Mte_m_t)[:, 1]
        # EBM
        p_te_ebm_m, _ = predict_torch_classifier(ebm_model, Xte_m_t, Mte_m_t)
        p_te_ebm_m = p_te_ebm_m[:, 1]
        # MoE-EBM
        p_te_moe_m, _ = predict_torch_classifier(moe_model, Xte_m_t, Mte_m_t)
        p_te_moe_m = p_te_moe_m[:, 1]
        # Logistic regression: zero-impute the newly-masked entries (matches
        # the zero-imputation in standardised space used at training time).
        Xte_lr_m = np.where(Mte_m > 0, split.X_test, 0.0)
        p_te_lr_m = lr_clf.predict_proba(Xte_lr_m)[:, 1]
        miss[f"p={p_extra:.1f}"] = {
            "logreg":        metrics_with_ci(split.y_test, p_te_lr_m,  seed=seed),
            "xgb":           metrics_with_ci(split.y_test, p_te_xgb_m, seed=seed),
            "mlp":           metrics_with_ci(split.y_test, p_te_mlp_m, seed=seed),
            "deep_ensemble": metrics_with_ci(split.y_test, p_te_ens_m, seed=seed),
            "ebm":           metrics_with_ci(split.y_test, p_te_ebm_m, seed=seed),
            "moe_ebm":       metrics_with_ci(split.y_test, p_te_moe_m, seed=seed),
        }
    results["missingness"] = miss

    # ---- Expert specialisation analysis -----------------------------------
    print("  [expert specialisation]")
    moe_model.eval()
    with torch.no_grad():
        gate = moe_model.gate_probs(Xte, Mte).cpu().numpy()   # N x K
    # Assign each patient to argmax expert; compute group-level statistics.
    assign = gate.argmax(axis=1)
    feat_names = split.feature_names
    Xte_raw = split.X_test * split.feat_stds + split.feat_means * split.M_test  # de-standardise observed
    expert_stats = []
    for k in range(moe_model.cfg.n_experts):
        idx = (assign == k)
        if idx.sum() == 0:
            continue
        share = float(idx.mean())
        prev = float(split.y_test[idx].mean())
        # Means and missingness for each feature in this cluster.
        Xk = Xte_raw[idx]
        Mk = split.M_test[idx]
        # Take mean over observed entries only.
        feat_summary = {}
        for j, name in enumerate(feat_names):
            mk_j = Mk[:, j] > 0
            if mk_j.sum() > 5:
                feat_summary[name] = {
                    "mean": float(Xk[mk_j, j].mean()),
                    "miss_rate": float(1.0 - mk_j.mean()),
                }
        expert_stats.append({
            "expert": int(k),
            "share": share,
            "prevalence": prev,
            "features": feat_summary,
        })
    results["expert_analysis"] = {"experts": expert_stats}

    # ---- Post-hoc temperature scaling on validation set --------------------
    print("  [temperature scaling]")
    val_preds = _val_preds_for_calib(lr_clf, xgb_clf, mlp_model, ens,
                                     ebm_model, moe_model, split, data)
    temps = {name: fit_temperature(pv, yv) for name, (pv, yv) in val_preds.items()}
    results["temperatures"] = temps

    name_to_iid_pred = {
        "logreg":        p_te,
        "xgb":           p_te_xgb,
        "mlp":           p_te_mlp,
        "deep_ensemble": p_te_ens,
        "ebm":           p_te_ebm,
        "moe_ebm":       p_te_moe,
    }
    name_to_ood_pred = {
        "logreg":        p_ood,
        "xgb":           p_ood_xgb,
        "mlp":           p_ood_mlp,
        "deep_ensemble": p_ood_ens,
        "ebm":           p_ood_ebm,
        "moe_ebm":       p_ood_moe,
    }
    cal_results = {}
    for name, p_iid in name_to_iid_pred.items():
        T = temps[name]
        p_iid_c = apply_temperature(p_iid, T)
        p_ood_c = apply_temperature(name_to_ood_pred[name], T)
        cal_results[name] = {
            "T": T,
            "iid": metrics_with_ci(split.y_test, p_iid_c, seed=seed),
            "ood": metrics_with_ci(split.y_ood, p_ood_c, seed=seed),
        }
    results["models_calibrated"] = cal_results

    # ---- Synthetic OOD via feature corruption (Gaussian noise) -------------
    print("  [synthetic OOD via Gaussian feature noise]")
    rng2 = np.random.default_rng(seed + 7)
    corrupt = {}
    for sigma in noise_levels:
        if sigma == 0.0:
            continue
        noise = rng2.normal(0.0, sigma, size=split.X_test.shape).astype(np.float32)
        X_noisy = (split.X_test + noise * split.M_test).astype(np.float32)
        X_noisy_t = torch.as_tensor(X_noisy, dtype=torch.float32)
        M_t = torch.as_tensor(split.M_test, dtype=torch.float32)
        # OOD scores per model
        # MLP free energy
        _, fe_mlp_corr = predict_mlp(mlp_model, X_noisy_t, M_t)
        fe_mlp_clean = fe_te_mlp
        # Ensemble free energy
        fe_ens_corr = ensemble_free_energy(ens, X_noisy_t, M_t)
        # EBM free energy
        _, fe_ebm_corr = predict_torch_classifier(ebm_model, X_noisy_t, M_t)
        # MoE-EBM free energy
        _, fe_moe_corr = predict_torch_classifier(moe_model, X_noisy_t, M_t)
        # Predictive entropy from XGB
        Xte_xgb = np.where(split.M_test > 0, split.X_test, np.nan)
        Xte_xgb_corr = Xte_xgb + np.where(split.M_test > 0, noise, 0.0)
        p_xgb_corr = xgb_clf.predict_proba(Xte_xgb_corr)[:, 1]
        ent_xgb_clean = predictive_entropy(p_te_xgb)
        ent_xgb_corr = predictive_entropy(p_xgb_corr)
        # Logreg entropy
        Xte_lr_corr = X_noisy
        p_lr_corr = lr_clf.predict_proba(Xte_lr_corr)[:, 1]
        ent_lr_corr = predictive_entropy(p_lr_corr)
        ent_lr_clean = predictive_entropy(p_te)

        corrupt[f"sigma={sigma:.1f}"] = {
            "logreg_entropy":      ood_detection_auroc(ent_lr_clean, ent_lr_corr),
            "xgb_entropy":         ood_detection_auroc(ent_xgb_clean, ent_xgb_corr),
            "mlp_freeenergy":      ood_detection_auroc(fe_mlp_clean, fe_mlp_corr),
            "ensemble_freeenergy": ood_detection_auroc(s_te_ens_fe, fe_ens_corr),
            "ebm_freeenergy":      ood_detection_auroc(fe_te_ebm, fe_ebm_corr),
            "moe_freeenergy":      ood_detection_auroc(fe_te_moe, fe_moe_corr),
        }
    results["shift_corrupt"] = corrupt

    # ---- Save raw arrays for figure generation ----------------------------
    seed_dir = outdir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        seed_dir / "preds.npz",
        y_test=split.y_test, y_ood=split.y_ood,
        p_te_logreg=p_te, p_ood_logreg=p_ood,
        p_te_xgb=p_te_xgb, p_ood_xgb=p_ood_xgb,
        p_te_mlp=p_te_mlp, p_ood_mlp=p_ood_mlp,
        fe_te_mlp=fe_te_mlp, fe_ood_mlp=fe_ood_mlp,
        p_te_ens=p_te_ens, p_ood_ens=p_ood_ens,
        s_te_ens_fe=s_te_ens_fe, s_ood_ens_fe=s_ood_ens_fe,
        p_te_ebm=p_te_ebm, p_ood_ebm=p_ood_ebm,
        fe_te_ebm=fe_te_ebm, fe_ood_ebm=fe_ood_ebm,
        p_te_moe=p_te_moe, p_ood_moe=p_ood_moe,
        fe_te_moe=fe_te_moe, fe_ood_moe=fe_ood_moe,
        gate_test=gate,
    )
    with (seed_dir / "raw.json").open("w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"  saved -> {seed_dir}")
    return results


def main(args):
    df = pd.read_pickle(args.data)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.n_seeds))
    all_results = []
    for s in seeds:
        r = run_seed(df, s, out)
        all_results.append(r)
    with (out / "all_results.json").open("w") as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nWrote consolidated results -> {out / 'all_results.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/nhanes.pkl")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--n-seeds", type=int, default=5)
    main(ap.parse_args())
