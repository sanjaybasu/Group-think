#!/usr/bin/env bash
# Full end-to-end reproduction. Expects: python3 with the deps from README.
set -euo pipefail

cd "$(dirname "$0")"

echo "[1/5] Downloading NHANES + LMF (skips files already present)..."
python3 code/01_download.py --outdir data/nhanes_raw

echo "[2/5] Preprocessing into analysis-ready cohort..."
python3 code/02_preprocess.py \
    --raw-dir data/nhanes_raw \
    --out     data/processed/nhanes.pkl

echo "[3/5] Training and evaluating all six models for 5 seeds..."
PYTHONPATH=code python3 code/03_run_experiments.py \
    --data    data/processed/nhanes.pkl \
    --outdir  results \
    --n-seeds 5

echo "[4/5] Building LaTeX tables..."
PYTHONPATH=code python3 code/04_aggregate.py \
    --results results/all_results.json \
    --data    data/processed/nhanes.pkl \
    --outdir  paper/tables

echo "[5/5] Building figures..."
PYTHONPATH=code python3 code/05_make_figures.py \
    --results results \
    --figdir  paper/figures

if command -v pdflatex >/dev/null 2>&1; then
    echo "Building PDF..."
    (cd paper && pdflatex -interaction=nonstopmode main.tex >/dev/null
                 bibtex main >/dev/null
                 pdflatex -interaction=nonstopmode main.tex >/dev/null
                 pdflatex -interaction=nonstopmode main.tex >/dev/null)
    echo "PDF: paper/main.pdf"
fi

echo "Done."
