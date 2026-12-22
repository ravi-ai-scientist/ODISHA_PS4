# Run locally

    pip install -r requirements.txt
    python s4_failure_risk.py --data data --team TEAM01 --out predictions

Put the challenge files in `data/`. Either the 5 CSVs or the portal's Parquet layout (`train/`, `val/`, `test/`, `reference/`) works. The data is never committed.

The command prints both validation checks (AP 0.674 and 0.625) and writes `predictions/TEAM01_S4_predictions.csv`.

- `notebooks/S4_failure_risk_v3.ipynb`: the same pipeline, cell by cell.
- `notebooks/S4_tabfm_benchmark.ipynb`: an optional benchmark against Google TabFM. It needs the gated Hugging Face weights.
