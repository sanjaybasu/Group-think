"""Preprocess NHANES into a single analysis-ready table.

- Reads XPT files (SAS transport) via pyreadstat.
- Parses the NCHS Public-Use Linked Mortality File (fixed-width).
- Restricts to adults age >= 40 with non-missing mortality eligibility.
- Builds a curated feature set spanning demographics, exam, labs, questionnaire.
- Defines the primary outcome: 5-year all-cause mortality
  (1 = died within 60 months of NHANES interview; 0 = alive at >=60 months
   or known alive at follow-up censoring with >=60 months of follow-up).
  Participants with censored follow-up < 60 months and alive are excluded
  from the primary cohort so that the binary label is well-defined.

LMF column layout (NCHS public release notes; SAS read-in program):
  position (1-indexed)   field            type
  1-6                    SEQN             int
  15                     ELIGSTAT         int   (1=eligible, 2=under 18 not elig, 3=other)
  16                     MORTSTAT         int   (0=alive, 1=deceased, blank=ineligible/under 18)
  17-19                  UCOD_LEADING     str   (3 chars or blank)
  20                     DIABETES         int   (0/1/blank)
  21                     HYPERTEN         int   (0/1/blank)
  43-45                  PERMTH_INT       int   (months from interview)
  46-48                  PERMTH_EXM       int   (months from MEC exam)
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

warnings.filterwarnings("ignore", category=FutureWarning)

CYCLES = [
    ("1999-2000", ""),
    ("2001-2002", "_B"),
    ("2003-2004", "_C"),
    ("2005-2006", "_D"),
    ("2007-2008", "_E"),
    ("2009-2010", "_F"),
    ("2011-2012", "_G"),
    ("2013-2014", "_H"),
]

# Variables we try to extract from each component. Codebook abbreviations
# follow NHANES standard variable names.
WANT = {
    "DEMO": ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "INDFMPIR"],
    "BMX":  ["SEQN", "BMXBMI", "BMXWAIST", "BMXHT", "BMXWT"],
    "BPX":  ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXDI1", "BPXDI2", "BPXDI3"],
    "TCHOL": ["SEQN", "LBXTC"],
    "HDL":  ["SEQN", "LBDHDD"],          # newer cycles
    "TRIGLY": ["SEQN", "LBXTR", "LBDLDL"],
    "GLU":  ["SEQN", "LBXGLU"],
    "GHB":  ["SEQN", "LBXGH"],
    "BIOPRO": ["SEQN", "LBXSCR", "LBXSUA", "LBXSAL", "LBXSGB", "LBXSCH", "LBXSAPSI"],
    "CBC":  ["SEQN", "LBXWBCSI", "LBXHGB", "LBXPLTSI", "LBXMCVSI", "LBXRDW"],
    "CRP":  ["SEQN", "LBXCRP"],
    "SMQ":  ["SEQN", "SMQ020", "SMQ040"],
    "ALQ":  ["SEQN", "ALQ101", "ALQ110", "ALQ120Q", "ALQ130"],
    "MCQ":  ["SEQN", "MCQ160A", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E",
             "MCQ160F", "MCQ160K", "MCQ160L", "MCQ220"],
    "DIQ":  ["SEQN", "DIQ010"],
    "BPQ":  ["SEQN", "BPQ020", "BPQ050A", "BPQ080"],
    "PAQ":  ["SEQN", "PAD200", "PAD320"],   # vigorous/moderate activity (older format)
}

# Components where HDL was reported within TCHOL in early cycles.
# We handle missing files gracefully.


def read_xpt(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size < 1024:
        return None
    try:
        df, _ = pyreadstat.read_xport(str(path))
        df.columns = [c.upper() for c in df.columns]
        return df
    except Exception as e:
        print(f"  ! failed to read {path.name}: {e}")
        return None


def load_cycle(raw_dir: Path, suffix: str) -> pd.DataFrame | None:
    parts: dict[str, pd.DataFrame] = {}
    for comp, cols in WANT.items():
        p = raw_dir / "xpt" / f"{comp}{suffix}.xpt"
        df = read_xpt(p)
        if df is None:
            continue
        keep = [c for c in cols if c in df.columns]
        if "SEQN" not in keep:
            continue
        parts[comp] = df[keep].drop_duplicates("SEQN")
    if "DEMO" not in parts:
        return None
    merged = parts["DEMO"]
    for comp, df in parts.items():
        if comp == "DEMO":
            continue
        merged = merged.merge(df, on="SEQN", how="left")
    return merged


def parse_lmf(path: Path) -> pd.DataFrame:
    """Parse the fixed-width NCHS linked mortality file."""
    if not path.exists():
        return pd.DataFrame()
    # Fixed-width column specifications (0-indexed half-open ranges).
    colspecs = [
        ("SEQN", 0, 6),
        ("ELIGSTAT", 14, 15),
        ("MORTSTAT", 15, 16),
        ("UCOD_LEADING", 16, 19),
        ("DIABETES", 19, 20),
        ("HYPERTEN", 20, 21),
        ("PERMTH_INT", 42, 45),
        ("PERMTH_EXM", 45, 48),
    ]
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        if not line.strip():
            continue
        row = {}
        for name, lo, hi in colspecs:
            tok = line[lo:hi].strip()
            row[name] = tok if tok != "" else None
        rows.append(row)
    df = pd.DataFrame(rows)
    for c in ["SEQN", "ELIGSTAT", "MORTSTAT", "DIABETES", "HYPERTEN",
              "PERMTH_INT", "PERMTH_EXM"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Recode categoricals and create averages from repeated measures."""
    def mean_cols(cols):
        present = [c for c in cols if c in df.columns]
        if not present:
            return np.nan
        return df[present].mean(axis=1)

    out = df.copy()
    out["SBP"] = mean_cols(["BPXSY1", "BPXSY2", "BPXSY3"])
    out["DBP"] = mean_cols(["BPXDI1", "BPXDI2", "BPXDI3"])

    rename = {
        "RIDAGEYR": "age",
        "RIAGENDR": "sex_raw",
        "RIDRETH1": "race_raw",
        "DMDEDUC2": "educ_raw",
        "INDFMPIR": "income_ratio",
        "BMXBMI": "bmi",
        "BMXWAIST": "waist_cm",
        "BMXHT": "height_cm",
        "BMXWT": "weight_kg",
        "LBXTC": "chol_total",
        "LBDHDD": "chol_hdl",
        "LBXTR": "trig",
        "LBDLDL": "chol_ldl",
        "LBXGLU": "glucose",
        "LBXGH": "hba1c",
        "LBXSCR": "creatinine",
        "LBXSUA": "uric_acid",
        "LBXSAL": "albumin",
        "LBXSGB": "globulin",
        "LBXSCH": "tcho_serum",
        "LBXSAPSI": "alk_phos",
        "LBXWBCSI": "wbc",
        "LBXHGB": "hgb",
        "LBXPLTSI": "platelets",
        "LBXMCVSI": "mcv",
        "LBXRDW": "rdw",
        "LBXCRP": "crp",
    }
    out = out.rename(columns=rename)

    # Binary / categorical recodes; treat sentinel codes 7/9/77/99 as NaN.
    def yn(col, yes=1, no=2):
        if col not in out.columns:
            return pd.Series([np.nan] * len(out), index=out.index)
        s = out[col]
        return pd.Series(np.where(s == yes, 1.0, np.where(s == no, 0.0, np.nan)),
                         index=out.index)

    out["sex_female"] = yn("sex_raw", yes=2, no=1)
    # Race/ethnicity: dummy variables on RIDRETH1
    # 1=MexAm, 2=Other Hisp, 3=NH White, 4=NH Black, 5=Other
    for code, label in [(1, "mex_am"), (2, "oth_hisp"),
                        (3, "nh_white"), (4, "nh_black"), (5, "oth_race")]:
        out[f"race_{label}"] = (out.get("race_raw") == code).astype(float)

    # Education (DMDEDUC2, adults): 1=<9th, 2=9-11, 3=HS/GED, 4=some college, 5=>=college
    out["educ_lt_hs"]  = (out.get("educ_raw").isin([1, 2])).astype(float) if "educ_raw" in out else np.nan
    out["educ_hs"]     = (out.get("educ_raw") == 3).astype(float) if "educ_raw" in out else np.nan
    out["educ_some_c"] = (out.get("educ_raw") == 4).astype(float) if "educ_raw" in out else np.nan
    out["educ_coll"]   = (out.get("educ_raw") == 5).astype(float) if "educ_raw" in out else np.nan

    out["smoker_ever"]   = yn("SMQ020")
    out["smoker_current"] = (out.get("SMQ040").isin([1, 2])).astype(float) if "SMQ040" in out else np.nan
    out["alcohol_12_yr"] = yn("ALQ101")
    out["hist_chf"]      = yn("MCQ160B")
    out["hist_chd"]      = yn("MCQ160C")
    out["hist_angina"]   = yn("MCQ160D")
    out["hist_mi"]       = yn("MCQ160E")
    out["hist_stroke"]   = yn("MCQ160F")
    out["hist_emphy"]    = yn("MCQ160G") if "MCQ160G" in df.columns else np.nan
    out["hist_cancer"]   = yn("MCQ220")
    out["dm_dx"]         = yn("DIQ010")
    out["htn_dx"]        = yn("BPQ020")
    out["htn_med"]       = yn("BPQ050A")
    out["chol_dx"]       = yn("BPQ080")

    feat_cols = [
        "SEQN", "age", "sex_female",
        "race_mex_am", "race_oth_hisp", "race_nh_white", "race_nh_black", "race_oth_race",
        "educ_lt_hs", "educ_hs", "educ_some_c", "educ_coll",
        "income_ratio",
        "bmi", "waist_cm", "height_cm", "weight_kg",
        "SBP", "DBP",
        "chol_total", "chol_hdl", "trig", "chol_ldl",
        "glucose", "hba1c",
        "creatinine", "uric_acid", "albumin", "globulin", "alk_phos",
        "wbc", "hgb", "platelets", "mcv", "rdw", "crp",
        "smoker_ever", "smoker_current", "alcohol_12_yr",
        "hist_chf", "hist_chd", "hist_angina", "hist_mi", "hist_stroke", "hist_cancer",
        "dm_dx", "htn_dx", "htn_med", "chol_dx",
    ]
    feat_cols = [c for c in feat_cols if c in out.columns]
    return out[feat_cols]


def main(raw_dir: str, out_path: str) -> None:
    raw = Path(raw_dir)
    rows = []
    for cycle, suf in CYCLES:
        print(f"--- cycle {cycle} (suffix '{suf}') ---")
        feats = load_cycle(raw, suf)
        if feats is None:
            print("  no DEMO; skipping")
            continue
        feats = derive_features(feats)
        feats["cycle"] = cycle

        mort = parse_lmf(raw / "mort" / f"MORT_{cycle.replace('-', '_')}.dat")
        if mort.empty:
            print("  no mortality file; skipping")
            continue
        df = feats.merge(mort[["SEQN", "ELIGSTAT", "MORTSTAT",
                               "PERMTH_INT", "PERMTH_EXM",
                               "DIABETES", "HYPERTEN", "UCOD_LEADING"]],
                         on="SEQN", how="left")
        print(f"  participants: {len(df)}; mortality-linked: {df['ELIGSTAT'].notna().sum()}")
        rows.append(df)

    big = pd.concat(rows, ignore_index=True)
    print(f"\nTotal participants pre-filter: {len(big)}")

    # Restrict to adults 40+ (per the LMF's standard ascertainment population)
    big = big[big["age"] >= 40].copy()
    print(f"After age >= 40: {len(big)}")

    # Eligible for mortality follow-up
    big = big[big["ELIGSTAT"] == 1].copy()
    print(f"Eligible for mortality: {len(big)}")

    # Define 5-year mortality (60 months) using PERMTH_INT.
    # Drop censored-alive with < 60 months of follow-up to keep label well-defined.
    pm = big["PERMTH_INT"]
    mort = big["MORTSTAT"]
    label = np.where(
        mort == 1, np.where(pm <= 60, 1, 0),    # died within 60 mo -> positive
        np.where(pm >= 60, 0, np.nan)            # alive with >=60 mo -> negative
    )
    big["y_mort5"] = label
    big = big[big["y_mort5"].notna()].copy()
    big["y_mort5"] = big["y_mort5"].astype(int)
    print(f"With well-defined 5y mortality label: {len(big)}")
    print(f"Mortality rate: {big['y_mort5'].mean():.4f}")

    # Same for 10y mortality (120 months)
    pm = big["PERMTH_INT"]
    label10 = np.where(
        big["MORTSTAT"] == 1, np.where(pm <= 120, 1, 0),
        np.where(pm >= 120, 0, np.nan)
    )
    big["y_mort10"] = label10  # may be NaN for some

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    big.to_pickle(out)
    print(f"\nWrote {len(big)} rows x {big.shape[1]} cols -> {out}")
    print("Per-cycle counts:")
    print(big["cycle"].value_counts().sort_index())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/nhanes_raw")
    ap.add_argument("--out", default="data/processed/nhanes.pkl")
    a = ap.parse_args()
    main(a.raw_dir, a.out)
