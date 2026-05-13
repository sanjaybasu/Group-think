"""Data utilities: splits, scaling, missingness handling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

NON_FEATURE_COLS = {
    "SEQN", "cycle", "ELIGSTAT", "MORTSTAT",
    "PERMTH_INT", "PERMTH_EXM", "DIABETES", "HYPERTEN",
    "UCOD_LEADING", "y_mort5", "y_mort10",
}

IID_CYCLES = {
    "1999-2000", "2001-2002", "2003-2004", "2005-2006",
    "2007-2008", "2009-2010",
}
OOD_CYCLES = {"2011-2012", "2013-2014"}


@dataclass
class Split:
    X_train: np.ndarray
    M_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    M_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray   # IID test (held out from IID_CYCLES)
    M_test: np.ndarray
    y_test: np.ndarray
    X_ood: np.ndarray    # external test from OOD_CYCLES (later cycles)
    M_ood: np.ndarray
    y_ood: np.ndarray
    feature_names: list[str]
    feat_means: np.ndarray
    feat_stds: np.ndarray


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def build_arrays(df: pd.DataFrame, feat_cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = df[feat_cols].to_numpy(dtype=np.float32)
    M = (~np.isnan(X)).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)
    y = df["y_mort5"].to_numpy(dtype=np.int64)
    return X, M, y


def make_split(df: pd.DataFrame, seed: int = 0,
               val_frac: float = 0.15, test_frac: float = 0.15) -> Split:
    feat_cols = feature_columns(df)
    iid = df[df["cycle"].isin(IID_CYCLES)].reset_index(drop=True)
    ood = df[df["cycle"].isin(OOD_CYCLES)].reset_index(drop=True)

    Xi, Mi, yi = build_arrays(iid, feat_cols)
    Xo, Mo, yo = build_arrays(ood, feat_cols)

    # Stratified train/val/test on the IID partition.
    idx = np.arange(len(Xi))
    train_idx, hold_idx = train_test_split(
        idx, test_size=val_frac + test_frac, stratify=yi, random_state=seed)
    val_rel = val_frac / (val_frac + test_frac)
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=1 - val_rel, stratify=yi[hold_idx],
        random_state=seed + 1)

    # Standardise continuous features using training-set statistics computed
    # only over observed entries; missing slots are zero-imputed downstream
    # (the model receives both the imputed value and the observation mask).
    mu = np.zeros(Xi.shape[1], dtype=np.float32)
    sd = np.ones(Xi.shape[1], dtype=np.float32)
    Mtr = Mi[train_idx]
    Xtr = Xi[train_idx]
    for j in range(Xi.shape[1]):
        obs = Mtr[:, j] > 0
        if obs.sum() > 10:
            mu[j] = Xtr[obs, j].mean()
            s = Xtr[obs, j].std()
            sd[j] = s if s > 1e-6 else 1.0

    def standardise(X: np.ndarray, M: np.ndarray) -> np.ndarray:
        Xs = (X - mu) / sd
        Xs = Xs * M     # keep "missing" slots at 0 in the standardised space
        return Xs.astype(np.float32)

    Xi_s = standardise(Xi, Mi)
    Xo_s = standardise(Xo, Mo)

    return Split(
        X_train=Xi_s[train_idx], M_train=Mi[train_idx], y_train=yi[train_idx],
        X_val=Xi_s[val_idx],     M_val=Mi[val_idx],     y_val=yi[val_idx],
        X_test=Xi_s[test_idx],   M_test=Mi[test_idx],   y_test=yi[test_idx],
        X_ood=Xo_s,              M_ood=Mo,              y_ood=yo,
        feature_names=feat_cols,
        feat_means=mu,
        feat_stds=sd,
    )


def to_torch(split: Split, device: str = "cpu"):
    """Materialise the split as torch tensors on the requested device."""
    def t(x, dtype):
        return torch.as_tensor(x, dtype=dtype, device=device)
    return {
        "train": (t(split.X_train, torch.float32), t(split.M_train, torch.float32), t(split.y_train, torch.long)),
        "val":   (t(split.X_val,   torch.float32), t(split.M_val,   torch.float32), t(split.y_val,   torch.long)),
        "test":  (t(split.X_test,  torch.float32), t(split.M_test,  torch.float32), t(split.y_test,  torch.long)),
        "ood":   (t(split.X_ood,   torch.float32), t(split.M_ood,   torch.float32), t(split.y_ood,   torch.long)),
    }


def apply_extra_missingness(X: np.ndarray, M: np.ndarray, p_extra: float,
                            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Drop additional features (uniformly at random) at test time."""
    if p_extra <= 0:
        return X, M
    drop = rng.random(M.shape) < p_extra
    new_mask = M * (1 - drop.astype(np.float32))
    new_X = X * new_mask
    return new_X.astype(np.float32), new_mask.astype(np.float32)
