"""Problem 4 (S4): transformer failure-risk ranking, Odisha Energy Innovation Hackathon 2027.

Target (per Data Guide): a candidate fails if it has >=1 Breakdown or Corrective
notification whose malfunction starts in the test window (Jun-Sep 2026).
Metric: average precision. Model v3: LR + random forest + CatBoost; 9 features incl. feeder history and feeder loading. Output: <TeamID>_S4_predictions.csv (dt_maint_id, failure_score).

Usage:
    python s4_failure_risk.py --data DATA_DIR --team TEAM01 [--out OUT_DIR]
DATA_DIR holds train/, val/, test/, reference/ (Parquet or CSV), or the flat
CSV names train_maintenance_notifications.csv, etc.
"""
import argparse, os, re, difflib, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from catboost import CatBoostClassifier
warnings.filterwarnings("ignore")

HORIZON_MONTHS = 4
TRAIN_CUTOFFS = ["2025-12-01", "2026-01-01", "2026-02-01"]   # labels fully observed (<= May 2026)
SCORE_CUTOFF = "2026-06-01"
UNPLANNED = {"Breakdown Maintenance", "Corrective Maintenance"}

# ---------------------------------------------------------------- loading
def load(data, folder, table):
    for p in [os.path.join(data, folder, table + ".parquet"), os.path.join(data, folder, table),
              os.path.join(data, folder, table + ".csv"), os.path.join(data, f"{folder}_{table}.csv")]:
        if os.path.exists(p):
            return pd.read_parquet(p) if not p.endswith(".csv") else pd.read_csv(p)
    raise FileNotFoundError(f"{folder}/{table} not found under {data}")

norm = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper().replace("[DT]", ""))

def kva(s):
    r = re.search(r"(\d+)\s*KVA", str(s).upper())
    return float(r.group(1)) if r else np.nan

# ---------------------------------------------------------------- events
def prepare_events(data):
    ev = pd.concat([load(data, "train", "maintenance_notifications"),
                    load(data, "val", "maintenance_notifications")], ignore_index=True)
    # one functional location per dt_maint_id -> recover missing IDs
    fl2id = (ev.dropna(subset=["dt_maint_id"]).drop_duplicates("functional_location_text")
               .set_index("functional_location_text").dt_maint_id)
    miss = ev.dt_maint_id.isna()
    ev.loc[miss, "dt_maint_id"] = ev.loc[miss, "functional_location_text"].map(fl2id)
    ev = ev.dropna(subset=["dt_maint_id"]).copy()
    ev["ms"] = pd.to_datetime(ev.malfunct_start)
    ev["unpl"] = ev.notification_type.isin(UNPLANNED)
    ev["bd"] = ev.notification_type.eq("Breakdown Maintenance")
    t = ev.notification_text.astype(str).str.upper()
    ev["fail_txt"] = t.str.contains("FAIL|BURNT|BURN")
    ev["tyco"] = t.str.replace(" ", "").str.contains("TYCO")
    return ev

# ---------------------------------------------------------------- static attributes + loading match
def static_features(data, ev):
    master = load(data, "reference", "dt_master")
    ld = load(data, "reference", "dt_peak_loading_2026_05")
    st = (ev.sort_values("ms").groupby("dt_maint_id")
            .agg(fl=("functional_location_text", "last"), eq=("equipment_text", "last")).reset_index())
    st["zone"] = st.fl.str.replace("BCDD1 ", "").str.split(" SEC ").str[0].replace({"UNIT3": "UNIT-3"})
    st["name"] = st.fl.str.split(" SEC ").str[-1].str.strip()
    st["rating_kva"] = st["eq"].map(kva)
    st["nn"] = st.name.map(lambda s: norm(re.sub(r"\d+\s*KVA", "", s.upper())))

    ld["nn"] = ld.dt_name.map(norm)
    tod = pd.to_timedelta(ld.time_slot.astype(str)).dt.total_seconds() / 3600
    lg = (ld.assign(tod=tod, over=ld.persistent_loading_band.eq("Overloaded"),
                    under=ld.persistent_loading_band.eq("Under Loaded"))
            .groupby(["nn", "dt_capacity_kva"])
            .agg(ld_days=("loading_fraction", "size"), ld_mean=("loading_fraction", "mean"),
                 ld_max=("loading_fraction", "max"), ld_p90=("loading_fraction", lambda x: x.quantile(.9)),
                 ld_over=("over", "mean"), ld_under=("under", "mean"), ld_peakhr=("tod", "mean"))
            .reset_index())

    roman = lambda x: (re.search(r"(I{1,3}|IV)$", x) or [None])[0] if re.search(r"(I{1,3}|IV)$", x) else None
    def match(r):
        pool = lg[lg.dt_capacity_kva == r.rating_kva].nn.unique().tolist() if pd.notna(r.rating_kva) else []
        if r.nn in pool: return r.nn
        dg = re.sub(r"\D", "", r.nn)
        pool = [p for p in pool if re.sub(r"\D", "", p) == dg and p[:2] == r.nn[:2]]
        b = difflib.get_close_matches(r.nn, pool, n=1, cutoff=0.86)
        if not b: return None
        if roman(r.nn) != roman(b[0]) and abs(len(r.nn) - len(b[0])) == 1: return None
        return b[0]
    st["ld_nn"] = st.apply(match, axis=1)
    st = st.merge(lg.rename(columns={"nn": "ld_nn", "dt_capacity_kva": "rating_kva"}),
                  on=["ld_nn", "rating_kva"], how="left").drop_duplicates("dt_maint_id")
    master["nn"] = master.dt_name.map(norm)
    st["rating_kva"] = st.rating_kva.fillna(st.nn.map(master.drop_duplicates("nn").set_index("nn").rating_kva))
    # feeder: master rows with the same name and kVA; kept only when they agree on one feeder
    fm = (st[["dt_maint_id", "nn", "rating_kva"]].merge(master[["nn", "rating_kva", "feeder_name"]], on=["nn", "rating_kva"], how="left")
            .groupby("dt_maint_id").feeder_name.agg(lambda x: x.iloc[0] if x.nunique() == 1 else np.nan))
    st["feeder"] = st.dt_maint_id.map(fm)
    # feeder loading: mean May loading of the master's transformers on the same feeder, each matched to the
    # loading table by name + kVA. (dt_loading_key is NOT used: one key covers several unrelated transformers.)
    lm = ld.groupby(["nn", "dt_capacity_kva"]).loading_fraction.mean().rename("lf").reset_index()
    mf = master.merge(lm, left_on=["nn", "rating_kva"], right_on=["nn", "dt_capacity_kva"], how="left")
    st["feeder_ld"] = st.feeder.map(mf.groupby("feeder_name").lf.mean())
    return st

# ---------------------------------------------------------------- snapshot features at a cutoff
# v2: 8 core features + 2 feeder features (unplanned jobs on other transformers of the same feeder).
# Chosen over the 21-feature v1 because it scored higher on both out-of-time checks; v1 kept for reference.
# feeder_known (whether the name matched the master) is computed but not used: it is a matching artefact.
FEATURES_V1 = ["n_any", "n_unpl", "n_bd", "n_pm", "n_fail", "n_tyco", "n_unpl_3m", "days_last_any",
               "days_last_unpl", "days_first", "ever_unpl", "pm_only", "log_kva", "ld_matched", "ld_mean",
               "ld_max", "ld_p90", "ld_over", "ld_under", "ld_peakhr", "zone_unpl_rate"]
FEATURES_V2 = ["n_unpl", "n_unpl_3m", "days_last_unpl", "log_kva", "zone_unpl_rate", "ld_mean", "ld_under",
               "ld_matched", "feeder_unpl_other", "feeder_unpl3m_other"]
# v3: ld_mean replaced by ld_best = own May loading, else the feeder's average May loading.
# ld_matched / feeder_known are computed but not used: they record whether a name matched, not the asset.
FEATURES = ["n_unpl", "n_unpl_3m", "days_last_unpl", "log_kva", "zone_unpl_rate", "ld_best", "ld_under",
            "feeder_unpl_other", "feeder_unpl3m_other"]

def snapshot(ev, st, cutoff, ids=None, label=True):
    t = pd.Timestamp(cutoff)
    past = ev[ev.ms < t]
    if ids is None:  # mirror the test set: only transformers already seen before the cutoff
        ids = past.dt_maint_id.unique()
    f = pd.DataFrame({"dt_maint_id": ids})
    g = past.groupby("dt_maint_id")
    agg = pd.DataFrame({"n_any": g.size(), "n_unpl": g.unpl.sum(), "n_bd": g.bd.sum(),
                        "n_pm": g.unpl.apply(lambda x: (~x).sum()), "n_fail": g.fail_txt.sum(),
                        "n_tyco": g.tyco.sum(), "days_last_any": (t - g.ms.max()).dt.days,
                        "days_first": (t - g.ms.min()).dt.days})
    agg["days_last_unpl"] = (t - past[past.unpl].groupby("dt_maint_id").ms.max()).dt.days
    agg["n_unpl_3m"] = past[past.ms >= t - pd.DateOffset(months=3)].groupby("dt_maint_id").unpl.sum()
    f = f.merge(agg, left_on="dt_maint_id", right_index=True, how="left")
    for c in ["n_any", "n_unpl", "n_bd", "n_pm", "n_fail", "n_tyco", "n_unpl_3m"]: f[c] = f[c].fillna(0)
    for c in ["days_last_any", "days_first", "days_last_unpl"]: f[c] = f[c].fillna(400).clip(upper=400)
    f["ever_unpl"] = (f.n_unpl > 0).astype(int)
    f["pm_only"] = ((f.n_pm > 0) & (f.n_unpl == 0)).astype(int)
    f = f.merge(st[["dt_maint_id", "zone", "rating_kva", "ld_days", "ld_mean", "ld_max", "ld_p90",
                    "ld_over", "ld_under", "ld_peakhr"]], on="dt_maint_id", how="left")
    zz = past.merge(st[["dt_maint_id", "zone"]], on="dt_maint_id")
    f["zone_unpl_rate"] = f.zone.map(zz.groupby("zone").unpl.sum() / zz.groupby("zone").dt_maint_id.nunique()).fillna(0)
    # feeder: unplanned jobs on OTHER transformers of the same feeder, before the cutoff
    fd = f.dt_maint_id.map(st.set_index("dt_maint_id").feeder)
    pf = past.assign(feeder=past.dt_maint_id.map(st.set_index("dt_maint_id").feeder))
    fe = pf.groupby("feeder").unpl.sum(); fe3 = pf[pf.ms >= t - pd.DateOffset(months=3)].groupby("feeder").unpl.sum()
    f["feeder_unpl_other"] = (fd.map(fe).fillna(0) - f.n_unpl).clip(lower=0)
    f["feeder_unpl3m_other"] = (fd.map(fe3).fillna(0) - f.n_unpl_3m).clip(lower=0)
    f["feeder_known"] = fd.notna().astype(int)
    f["ld_matched"] = f.ld_mean.notna().astype(int)
    fl = f.dt_maint_id.map(st.set_index("dt_maint_id").feeder_ld)
    f["ld_best"] = f.ld_mean.where(f.ld_mean.notna(), fl).fillna(st.ld_mean.median())
    for c in ["ld_mean", "ld_max", "ld_p90", "ld_over", "ld_under", "ld_peakhr"]: f[c] = f[c].fillna(st[c].median())
    f["log_kva"] = np.log(f.rating_kva.fillna(250))
    if label:
        fut = ev[(ev.ms >= t) & (ev.ms < t + pd.DateOffset(months=HORIZON_MONTHS)) & ev.unpl]
        f["y"] = f.dt_maint_id.isin(fut.dt_maint_id).astype(int)
    return f

# ---------------------------------------------------------------- model
def fit(d, seeds=(0, 1, 2, 3, 4)):
    """Equal-weight average of logistic regression, a shallow random forest and CatBoost.
    Tree models are averaged over 5 seeds for stability."""
    X, y = d[FEATURES], d.y
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)).fit(X, y)
    rfs = [RandomForestClassifier(500, min_samples_leaf=5, max_depth=5, random_state=s).fit(X, y) for s in seeds]
    cbs = [CatBoostClassifier(iterations=500, learning_rate=0.03, depth=4, l2_leaf_reg=5, random_seed=s, verbose=0).fit(X, y) for s in seeds]
    def predict(x):
        x = x[FEATURES]
        return (lr.predict_proba(x)[:, 1] + np.mean([m.predict_proba(x)[:, 1] for m in rfs], 0)
                + np.mean([m.predict_proba(x)[:, 1] for m in cbs], 0)) / 3
    return predict

def metrics(y, s):
    y, s = np.asarray(y), np.asarray(s); o = np.argsort(-s)
    return {"n": len(y), "pos": int(y.sum()), "AP": average_precision_score(y, s),
            "P@20": y[o[:20]].mean(), "R@50": y[o[:50]].sum() / max(y.sum(), 1), "AUC": roc_auc_score(y, s),
            "random_AP": y.mean()}

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True); a.add_argument("--team", default="TEAM01"); a.add_argument("--out", default=".")
    a.add_argument("--candidates", default=None, help="optional path to a new candidates file")
    args = a.parse_args()

    ev = prepare_events(args.data); st = static_features(args.data, ev)
    snaps = {c: snapshot(ev, st, c) for c in TRAIN_CUTOFFS + ["2026-04-01"]}

    print("Out-of-time validation (train on earlier cutoffs, score a later one):")
    for trn, v in [(TRAIN_CUTOFFS[:2], "2026-02-01"), (TRAIN_CUTOFFS, "2026-04-01")]:
        m = metrics(snaps[v].y, fit(pd.concat([snaps[c] for c in trn]))(snaps[v]))
        print(f"  cutoff {v}: " + ", ".join(f"{k}={val:.3f}" if isinstance(val, float) else f"{k}={val}" for k, val in m.items()))

    model = fit(pd.concat([snaps[c] for c in TRAIN_CUTOFFS]))
    cand = pd.read_parquet(args.candidates) if args.candidates and args.candidates.endswith(".parquet") else \
           pd.read_csv(args.candidates) if args.candidates else load(args.data, "test", "prediction_candidates")
    ids = cand.dt_maint_id.drop_duplicates().values
    X = snapshot(ev, st, SCORE_CUTOFF, ids=ids, label=False)
    X["failure_score"] = model(X)
    # Guide: every transformer needs a distinct score -> break ties deterministically (by history, then ID)
    X = X.sort_values(["failure_score", "n_unpl", "dt_maint_id"], ascending=[False, False, True]).reset_index(drop=True)
    X["failure_score"] = X.failure_score.round(6) + (len(X) - X.index) * 1e-9
    assert X.failure_score.is_unique and np.isfinite(X.failure_score).all()
    sub = cand[["dt_maint_id"]].drop_duplicates().merge(X[["dt_maint_id", "failure_score"]], on="dt_maint_id", how="left")
    assert len(sub) == len(ids) and sub.failure_score.notna().all()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.team}_S4_predictions.csv")
    sub.to_csv(path, index=False, float_format="%.9f")
    print(f"Wrote {path} ({len(sub)} rows)")

if __name__ == "__main__":
    main()
