# Structural wall ML pipeline (open-and-run)

This repo contains a complete data engineering + modeling pipeline for the structural wall dataset in `Database_Negar.xlsx`.

## Quickstart (venv + pip)

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# Run (seeded + reproducible)
python working_version.py --data Database_Negar.xlsx --seed 42
```

## Quickstart (conda)

```bash
conda env create -f environment.yml
conda activate xai_new
python working_version.py --data Database_Negar.xlsx --seed 42
```

## One-liner runner

```bash
bash run_pipeline.sh Database_Negar.xlsx 42
```

## Reproducibility notes

- The pipeline sets `PYTHONHASHSEED`, `random.seed`, and `numpy.random.seed` based on `--seed`.
- Models that use randomness (train/test split, RF, XGBoost, NAM feature MLPs, EBM) are wired to the same seed by default.
- Exact numeric results can still vary slightly across OS/BLAS/CPU, but the run should be stable and repeatable on a given machine.

## Outputs

Running `working_version.py` will generate (in the project root):

- `model_results.csv`
- `feature_importance_by_model.csv`
- `eda_plots.png`, `distributions.png`, `model_comparison.png`
- `rf_importance.png`, `xgb_importance.png`, `nam_interpretability.png`, `nam_training.png`, `ebm_interpretability.png`

