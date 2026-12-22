# S4 · Transformer failure-risk ranking

Ranks the 329 candidate transformers by risk of a Breakdown or Corrective notification
starting between June and September 2026. The metric is average precision.

## Run
    pip install -r requirements.txt
    python s4_failure_risk.py --data path/to/S4 --team TEAM01 --out predictions/

The data folder can be the portal layout (train/, val/, test/, reference/, Parquet)
or flat CSVs. To score new test inputs from the technical committee, add
`--candidates new_candidates.parquet`.

## Method
- **Label:** at least one Breakdown or Corrective notification whose malfunction starts within 4 months of the cutoff.
- **Training:** rolling cutoffs on 1 Dec, 1 Jan and 1 Feb, so the 4-month labels are fully observed by May 2026.
  - Features use only notifications before each cutoff.
  - The candidate pool is transformers already seen before the cutoff, which mirrors how the test set was built.
- **Features (v3, 9 in total):**
  - own history: unplanned jobs in all history and in the last 3 months, and days since the last one
  - kVA rating and the section-level unplanned rate
  - feeder history: unplanned jobs on other transformers of the same feeder, in all history and in the last 3 months
  - May 2026 loading: the transformer's own loading, or its feeder's average loading when it has no own match, plus the share of days under-loaded
- **Loading join:** by name and kVA. `dt_loading_key` is not used, because one key covers several unrelated transformers in the loading table.
- **Model:** an equal blend of logistic regression, a shallow random forest and CatBoost, with the tree models averaged over 5 seeds. LightGBM and XGBoost alone were tested and overfit.
- **Scores:** made distinct, as the guide requires.
- **Validation (AP):**

  | Version | 1 Feb check | 1 Apr check | Pooled |
  |---|---|---|---|
  | v3 | 0.67 | 0.63 | 0.64 |
  | v2 | 0.36 | 0.64 | 0.46 |
  | v1 | 0.25 | 0.55 | — |

## Data
The data is never committed (NDA). `.gitignore` blocks data files.
