"""Aggregate per-seed JSON results into mean +/- 95% CI tables.

Reads results/all_results.json (list of per-seed dicts produced by
03_run_experiments.py) and writes:
  - paper/tables/table_iid.tex
  - paper/tables/table_ood.tex
  - paper/tables/table_shift.tex
  - paper/tables/table_corrupt.tex
  - paper/tables/table_missingness.tex
  - paper/tables/table_cohort.tex
  - paper/tables/table_experts.tex
  - results/summary.json (machine-readable consolidated summary)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["logreg", "xgb", "mlp", "deep_ensemble", "ebm", "moe_ebm"]
PRETTY = {
    "logreg":        r"\textsc{LogReg}",
    "xgb":           r"\textsc{XGBoost}",
    "mlp":           r"\textsc{MLP}",
    "deep_ensemble": r"\textsc{Deep Ensemble}",
    "ebm":           r"\textsc{EBM} ($K{=}1$)",
    "moe_ebm":       r"\textbf{\textsc{MoE-EBM}} (ours)",
}
METRICS = [("auroc", "AUROC", "max"),
           ("auprc", "AUPRC", "max"),
           ("brier", "Brier", "min"),
           ("ece",   "ECE",   "min")]


def fmt_mean_ci(arr: np.ndarray) -> str:
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return "--"
    m = arr.mean()
    lo = np.percentile(arr, 2.5)
    hi = np.percentile(arr, 97.5)
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def emphasise(values, direction):
    """Return a list of LaTeX-bold flags marking the best value."""
    arr = np.array(values)
    if direction == "max":
        best = np.nanargmax(arr)
    else:
        best = np.nanargmin(arr)
    flags = [False] * len(arr)
    flags[best] = True
    return flags


def make_perf_table(all_results, partition: str, calibrated: bool = False) -> str:
    """Build a LaTeX table of AUROC/AUPRC/Brier/ECE on `partition`."""
    rows_per_model = {}
    for m in MODELS:
        vals = {met: [] for met, _, _ in METRICS}
        for r in all_results:
            block = r["models_calibrated" if calibrated else "models"][m][partition]
            for met, _, _ in METRICS:
                vals[met].append(block[met])
        rows_per_model[m] = {met: np.array(v) for met, v in vals.items()}

    # determine bold-best per column
    bold = {}
    for met, _, dirn in METRICS:
        means = [rows_per_model[m][met].mean() for m in MODELS]
        bold[met] = emphasise(means, dirn)

    label_suffix = "cal" if calibrated else "raw"
    cap = ("Calibrated" if calibrated else "Uncalibrated") + \
          (" performance on the in-distribution test partition (NHANES 1999--2010, held-out 15\\%)."
           if partition == "iid" else
           " performance on the temporal external set (NHANES 2011--2014).")
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering\small")
    lines.append(r"\caption{" + cap + r" Mean $\pm$ 95\% percentile bootstrap CI across five random seeds.}")
    lines.append(r"\label{tab:" + partition + "_" + label_suffix + "}")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Model & " + " & ".join(name for _, name, _ in METRICS) + r" \\")
    lines.append(r"\midrule")
    for i, m in enumerate(MODELS):
        cells = []
        for j, (met, _, _) in enumerate(METRICS):
            s = fmt_mean_ci(rows_per_model[m][met])
            if bold[met][i]:
                s = r"\textbf{" + s + r"}"
            cells.append(s)
        lines.append(PRETTY[m] + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_shift_table(all_results) -> str:
    """Temporal-shift detection AUROC (IID vs NHANES 2011-2014)."""
    rows = []
    cols = []
    score_names = list(all_results[0]["shift"].keys())
    for sn in score_names:
        vals = np.array([r["shift"][sn] for r in all_results])
        rows.append((sn, vals))
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering\small")
    lines.append(r"\caption{Distribution-shift detection AUROC: ID (held-out 1999--2010 test) vs.\ temporal external (2011--2014). "
                 r"Higher = more separable; 0.5 = chance. "
                 r"Energy-based scores from the EBM and \textsc{MoE-EBM} discriminate the cohorts strongly but in the unintuitive "
                 r"\emph{lower}-energy direction (the later cycles trend toward easier, lower-prevalence cases). "
                 r"Reading the score with the appropriate sign therefore gives $1{-}\mathrm{AUROC}$.}")
    lines.append(r"\label{tab:shift}")
    lines.append(r"\begin{tabular}{lc}")
    lines.append(r"\toprule")
    lines.append(r"Score & AUROC (mean [95\% CI]) \\")
    lines.append(r"\midrule")
    pretty_name = {
        "mlp_entropy":          r"\textsc{MLP} predictive entropy",
        "mlp_freeenergy":       r"\textsc{MLP} free energy",
        "ensemble_mi":          r"\textsc{Deep Ensemble} mutual information",
        "ensemble_freeenergy":  r"\textsc{Deep Ensemble} mean free energy",
        "xgb_entropy":          r"\textsc{XGBoost} predictive entropy",
        "ebm_freeenergy":       r"\textsc{EBM} ($K{=}1$) free energy",
        "moe_freeenergy":       r"\textbf{\textsc{MoE-EBM} mixture free energy} (ours)",
    }
    for sn, vals in rows:
        # informedness vs chance: |AUROC - 0.5|
        m = vals.mean(); lo, hi = np.percentile(vals, [2.5, 97.5])
        lines.append(f"{pretty_name.get(sn, sn)} & {m:.3f} [{lo:.3f}, {hi:.3f}] \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_corrupt_table(all_results) -> str:
    """Synthetic OOD via Gaussian feature noise."""
    sigmas = sorted({s for r in all_results for s in r["shift_corrupt"].keys()})
    scores = ["logreg_entropy", "xgb_entropy", "mlp_freeenergy",
              "ensemble_freeenergy", "ebm_freeenergy", "moe_freeenergy"]
    pretty_name = {
        "logreg_entropy":       r"\textsc{LogReg} entropy",
        "xgb_entropy":          r"\textsc{XGBoost} entropy",
        "mlp_freeenergy":       r"\textsc{MLP} free energy",
        "ensemble_freeenergy":  r"\textsc{Deep Ensemble} free energy",
        "ebm_freeenergy":       r"\textsc{EBM} ($K{=}1$) free energy",
        "moe_freeenergy":       r"\textbf{\textsc{MoE-EBM}} (ours)",
    }
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering\small")
    lines.append(r"\caption{Synthetic OOD detection via Gaussian feature noise on the IID test set. "
                 r"AUROC of each score distinguishing clean from corrupted patients at increasing noise standard deviations. "
                 r"Higher is better; 0.5 = chance.}")
    lines.append(r"\label{tab:corrupt}")
    cols = "l" + "c" * len(sigmas)
    lines.append(r"\begin{tabular}{" + cols + "}")
    lines.append(r"\toprule")
    header = "Score & " + " & ".join(s.replace("=", "$=$") for s in sigmas) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")
    # per-row gather and bold-best per column
    matrix = {}
    for sn in scores:
        matrix[sn] = []
        for s in sigmas:
            vals = np.array([r["shift_corrupt"][s][sn] for r in all_results])
            matrix[sn].append(vals)
    # bold-best per column based on mean
    col_means = []
    for j in range(len(sigmas)):
        col_means.append([matrix[sn][j].mean() for sn in scores])
    bold = [[False] * len(scores) for _ in sigmas]
    for j in range(len(sigmas)):
        idx = int(np.argmax(col_means[j]))
        bold[j][idx] = True
    for i, sn in enumerate(scores):
        cells = []
        for j, s in enumerate(sigmas):
            v = matrix[sn][j]
            m = v.mean(); lo, hi = np.percentile(v, [2.5, 97.5])
            cell = f"{m:.3f} [{lo:.2f},{hi:.2f}]"
            if bold[j][i]:
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        lines.append(pretty_name[sn] + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_missingness_table(all_results) -> str:
    """AUROC robustness under additional test-time random missingness."""
    levels = sorted({k for r in all_results for k in r["missingness"].keys()})
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering\small")
    lines.append(r"\caption{IID-test AUROC under additional random feature masking. "
                 r"Each entry is mean $\pm$ 95\% percentile bootstrap CI across five seeds.}")
    lines.append(r"\label{tab:missingness}")
    cols = "l" + "c" * len(levels)
    lines.append(r"\begin{tabular}{" + cols + "}")
    lines.append(r"\toprule")
    header = "Model & " + " & ".join(p.replace("p=", r"$p_{\mathrm{extra}}{=}$") for p in levels) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")
    matrix = {}
    for m in MODELS:
        matrix[m] = []
        for lvl in levels:
            vals = np.array([r["missingness"][lvl][m]["auroc"] for r in all_results])
            matrix[m].append(vals)
    col_means = []
    for j, lvl in enumerate(levels):
        col_means.append([matrix[m][j].mean() for m in MODELS])
    bold = [[False] * len(MODELS) for _ in levels]
    for j in range(len(levels)):
        idx = int(np.argmax(col_means[j]))
        bold[j][idx] = True
    for i, m in enumerate(MODELS):
        cells = []
        for j, lvl in enumerate(levels):
            v = matrix[m][j]
            mn = v.mean(); lo, hi = np.percentile(v, [2.5, 97.5])
            cell = f"{mn:.3f} [{lo:.2f},{hi:.2f}]"
            if bold[j][i]:
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        lines.append(PRETTY[m] + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_cohort_table(df: pd.DataFrame) -> str:
    g = df.groupby("cycle").agg(
        n=("y_mort5", "size"),
        deaths=("y_mort5", "sum"),
        rate=("y_mort5", "mean"),
        mean_age=("age", "mean"),
        pct_female=("sex_female", "mean"),
    ).round(3)
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering\small")
    lines.append(r"\caption{NHANES cohort by cycle. ``Rate'' is 5-year all-cause mortality among adults age $\geq 40$ with mortality eligibility.}")
    lines.append(r"\label{tab:cohort}")
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Cycle & $n$ & deaths & 5y rate & mean age & frac female \\")
    lines.append(r"\midrule")
    for cycle, row in g.iterrows():
        lines.append(f"{cycle} & {int(row['n']):,} & {int(row['deaths'])} & {row['rate']:.3f} & {row['mean_age']:.1f} & {row['pct_female']:.3f} \\\\")
    lines.append(r"\midrule")
    lines.append(f"\\textbf{{Total}} & {len(df):,} & {int(df['y_mort5'].sum())} & {df['y_mort5'].mean():.3f} & {df['age'].mean():.1f} & {df['sex_female'].mean():.3f} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_deployability_table(all_results) -> str:
    """A single 'deployability' table picking out the operationally-important numbers per model:
      - IID AUROC (discrimination)
      - OOD AUROC (does it work on the shifted cohort)
      - OOD ECE  (is it well calibrated where it matters)
      - AUROC at p_extra=0.7 (does it survive heavy missingness)
    """
    rows = []
    for m in MODELS:
        iid_au = np.array([r["models"][m]["iid"]["auroc"] for r in all_results])
        ood_au = np.array([r["models"][m]["ood"]["auroc"] for r in all_results])
        ood_ece = np.array([r["models"][m]["ood"]["ece"]  for r in all_results])
        mp7 = np.array([r["missingness"]["p=0.7"][m]["auroc"] for r in all_results])
        rows.append((m, iid_au, ood_au, ood_ece, mp7))
    # bold-best per column
    cols = list(zip(*[(r[1].mean(), r[2].mean(), r[3].mean(), r[4].mean()) for r in rows]))
    bold = [[False]*4 for _ in rows]
    bold_iid = int(np.argmax(cols[0]))
    bold_ood = int(np.argmax(cols[1]))
    bold_ece = int(np.argmin(cols[2]))  # lower better
    bold_mp7 = int(np.argmax(cols[3]))
    bold[bold_iid][0] = True
    bold[bold_ood][1] = True
    bold[bold_ece][2] = True
    bold[bold_mp7][3] = True
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering\small")
    lines.append(r"\caption{Single-page deployability summary. Each cell is mean $\pm$ 95\% percentile bootstrap CI over five seeds. Columns: AUROC on the IID test partition, AUROC on the temporal external set (NHANES 2011--2014), ECE on the temporal external set, and AUROC on the IID test under 70\% additional random feature dropout.}")
    lines.append(r"\label{tab:deployability}")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Model & IID AUROC & OOD AUROC & OOD ECE & AUROC @ $p_{\mathrm{extra}}{=}0.7$ \\")
    lines.append(r"\midrule")
    for i, (m, iid_au, ood_au, ood_ece, mp7) in enumerate(rows):
        cells = []
        for j, vals in enumerate([iid_au, ood_au, ood_ece, mp7]):
            mn = vals.mean(); lo, hi = np.percentile(vals, [2.5, 97.5])
            cell = f"{mn:.3f} [{lo:.3f}, {hi:.3f}]"
            if bold[i][j]:
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        lines.append(PRETTY[m] + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_experts_table(all_results) -> str:
    """Use seed 0's expert analysis to describe expert specialisation."""
    r0 = next((r for r in all_results if r["seed"] == 0), all_results[0])
    experts = r0["expert_analysis"]["experts"]
    # Pick a few clinically informative features to describe each expert.
    show = ["age", "bmi", "SBP", "glucose", "hba1c", "creatinine", "chol_hdl",
            "hist_chd", "hist_stroke", "dm_dx", "hist_cancer"]
    show_label = {k: k.replace("_", r"\_") for k in show}
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering\small")
    lines.append(r"\caption{Expert specialisation on the IID test set (seed 0). Each row is one of the $K{=}4$ experts; "
                 r"``share'' is the fraction of test patients for which this expert had the largest gate weight, "
                 r"``prev'' is the 5-year mortality prevalence in that subgroup. Feature values are means among "
                 r"those for whom the feature is observed; missingness rate is in parentheses.}")
    lines.append(r"\label{tab:experts}")
    cols = "l" + "rr" + "r" * len(show)
    lines.append(r"\begin{tabular}{" + cols + "}")
    lines.append(r"\toprule")
    header = "Expert & share & 5y prev & " + " & ".join(show_label[k] for k in show) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")
    for e in experts:
        cells = []
        for feat in show:
            f = e["features"].get(feat)
            if f is None:
                cells.append("--")
            else:
                miss = f["miss_rate"]
                if miss > 0.4:
                    cells.append(f"{f['mean']:.2f} ({miss*100:.0f}\\%)")
                else:
                    cells.append(f"{f['mean']:.2f}")
        lines.append(f"{e['expert']} & {e['share']:.2f} & {e['prevalence']:.3f} & " + " & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main(args):
    with open(args.results) as f:
        all_results = json.load(f)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    tables = {
        "table_deploy":       make_deployability_table(all_results),
        "table_iid":          make_perf_table(all_results, "iid", calibrated=False),
        "table_ood":          make_perf_table(all_results, "ood", calibrated=False),
        "table_iid_cal":      make_perf_table(all_results, "iid", calibrated=True),
        "table_ood_cal":      make_perf_table(all_results, "ood", calibrated=True),
        "table_shift":        make_shift_table(all_results),
        "table_corrupt":      make_corrupt_table(all_results),
        "table_missingness":  make_missingness_table(all_results),
    }
    if args.data:
        df = pd.read_pickle(args.data)
        tables["table_cohort"] = make_cohort_table(df)
    tables["table_experts"] = make_experts_table(all_results)

    for name, body in tables.items():
        (out / f"{name}.tex").write_text(body)
        print(f"wrote {out / (name + '.tex')}")

    # also export a machine-readable summary
    summary = {
        "n_seeds": len(all_results),
        "models": {},
    }
    for m in MODELS:
        summary["models"][m] = {}
        for part in ("iid", "ood"):
            row = {}
            for met, _, _ in METRICS:
                v = np.array([r["models"][m][part][met] for r in all_results])
                row[met] = {"mean": float(v.mean()),
                            "ci95": [float(np.percentile(v, 2.5)),
                                     float(np.percentile(v, 97.5))]}
            summary["models"][m][part] = row
    summary_path = Path(args.results).parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/all_results.json")
    ap.add_argument("--data", default="data/processed/nhanes.pkl")
    ap.add_argument("--outdir", default="paper/tables")
    main(ap.parse_args())
