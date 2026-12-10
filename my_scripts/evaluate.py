#!/usr/bin/env python3
"""
Step 4 of the take-home: evaluate the trained model on data it has not seen.

    python my_scripts/evaluate.py

For each woman, the last observed cycle was held out of training (see train.py). Here we
compare, on day 0 of that held-out cycle, the model's predictions with the actual length:

  * Mean of past cycles  - the naive baseline asked for in the assignment
  * Median of past cycles - extra simple baseline (less pulled up by a forgotten log)
  * Model, s >= 0        - the paper's full model (allows that the next period may not be logged)
  * Model, s = 0         - same trained model, assuming the next period will be logged

Every method is scored against the ACTUAL held-out cycle length (not against each other):
    RMSE = sqrt( mean over women of (prediction - actual)^2 )

Delta RMSE (paired RMSE difference) = RMSE(method) - RMSE(mean baseline), computed on the same
women. Negative = smaller typical error than the mean baseline. Its 95% confidence interval
comes from a paired bootstrap: resample the women with replacement 5,000 times, recompute both
RMSEs on the same resample, and take the 2.5% and 97.5% percentiles of the difference.

Day by day (the paper's Figure 4 and Table 2): the model also saved a prediction for every
"current day" d = 0..60 of the held-out cycle ("it is day d and her period has not been logged
yet"). On day d only women whose held-out cycle is at least d days long are scored (the others
already had their period); this is the rule in the authors' code
(scripts/evaluate_predictive_models.py: truth set to NaN where day > cycle length).
The mean and median give the same prediction every day; the model updates its prediction.

Per woman (in the spirit of the paper's Figure 5): the day-0 error of every method for every
woman is saved, together with her regularity, measured like the paper by the median cycle
length difference (median CLD) of her history: the median of |cycle_k+1 - cycle_k| over her
past observed cycles (e.g. 30, 40, 25, 30 -> differences 10, 15, 5 -> median CLD 10).
A violin plot shows the model's absolute error (s >= 0) for groups of women by median CLD.
Note: the CLD is computed on OBSERVED cycles, so a forgotten log in the history (a ~58-day
cycle) makes a woman look less regular, exactly as an app would see her.

Outputs: printed tables, results/tables/eval_day0.csv, results/tables/eval_by_day.csv,
results/tables/error_by_regularity.csv and
data/processed/errors_per_woman.csv (kept out of results/ and out of git because it contains
each woman's held-out cycle length, which the data licence does not let us share)

Run python my_scripts/plots.py to draw figures from the saved results.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "data" / "processed" / "predictions"
RES_DIR = ROOT / "results" / "tables"
SIMULATED_FILE = ROOT / "my_data" / "simulated_skips.csv"
ERRORS_FILE = ROOT / "data" / "processed" / "errors_per_woman.csv"
# Regularity groups (median CLD, in days) for the violin plot; chosen so each group has ~20+ women
CLD_GROUPS = [("0-1", 0, 1), ("1.5-2", 1.5, 2), ("2.5-3", 2.5, 3), ("3.5-5", 3.5, 5), ("> 5", 5.5, np.inf)]
TABLE_DAYS = [0, 14, 21, 28, 30, 35, 40]   # days shown in the printed table (as in the paper's Table 2)
TAG = "skips"
DAY = 0            # column 0 = prediction made on day 0 of the held-out cycle
N_BOOT = 5000
SEED = 0


def load(name):
    return dict(np.load(PRED_DIR / f"{TAG}__{name}.npz", allow_pickle=True))


def rmse(pred, actual):
    return float(np.sqrt(np.mean((pred - actual) ** 2)))


def bootstrap_delta_rmse_ci(pred, base_pred, actual, n_boot=N_BOOT, seed=SEED):
    """95% paired-bootstrap CI of Delta RMSE = RMSE(pred) - RMSE(base_pred), resampling women."""
    rng = np.random.default_rng(seed)
    n = len(actual)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = rmse(pred[idx], actual[idx]) - rmse(base_pred[idx], actual[idx])
    return np.percentile(diffs, [2.5, 97.5])


def rmse_by_day(pred_by_day, actual):
    """RMSE on each day d, over the women whose held-out cycle is at least d days long."""
    days = np.arange(pred_by_day.shape[1])
    rmse_d, n_d = np.full(len(days), np.nan), np.zeros(len(days), dtype=int)
    for d in days:
        keep = actual >= d
        n_d[d] = keep.sum()
        if n_d[d] > 0:
            rmse_d[d] = rmse(pred_by_day[keep, d], actual[keep])
    return rmse_d, n_d


def evaluate_by_day(arrays, actual):
    """Compute and save RMSE per current day for every method."""
    curves, n_scored = {}, None
    for name, arr in arrays.items():
        curves[name], n_scored = rmse_by_day(arr.astype(float), actual)
    days = np.arange(len(n_scored))
    table = pd.DataFrame({"day": days, "women_scored": n_scored, **curves})
    table.round(3).to_csv(RES_DIR / "eval_by_day.csv", index=False)

    print("\nRMSE by current day (only women whose period has not come yet are scored)\n")
    print(table[table.day.isin(TABLE_DAYS)].round(2).to_string(index=False))

    print(f"\nSaved {RES_DIR / 'eval_by_day.csv'}")


def median_cld_per_woman():
    """Median |difference between consecutive past observed cycles| per woman (history = all but last)."""
    cycles = pd.read_csv(SIMULATED_FILE, dtype={"client_id": str}).sort_values(["client_id", "obs_index"])
    last = cycles.groupby("client_id")["obs_index"].transform("max")
    history = cycles[cycles["obs_index"] < last]
    return history.groupby("client_id")["observed_length"].apply(
        lambda x: float(np.median(np.abs(np.diff(x.to_numpy())))) if len(x) >= 2 else np.nan)


def save_errors_per_woman(mean_file, median_file, model_file, actual):
    """One row per woman: actual held-out length, each method's day-0 prediction and error."""
    ids = mean_file["user_ids"].astype(str)
    df = pd.DataFrame({
        "client_id": ids,
        "actual_length": actual.astype(int),
        "held_out_hides_forgotten_log": mean_file["target_n_skipped"] > 0,
        "n_history_cycles": mean_file["n_history"],
        "median_CLD": median_cld_per_woman().reindex(ids).to_numpy(),
    })
    df["median_CLD_group"] = None
    for label, lo, hi in CLD_GROUPS:
        df.loc[df["median_CLD"].between(lo, hi), "median_CLD_group"] = label
    for label, pred in (("mean", mean_file["pred_skip"][:, DAY]), ("median", median_file["pred_skip"][:, DAY]),
                        ("model_skip", model_file["pred_skip"][:, DAY]), ("model_s0", model_file["pred_s0"][:, DAY])):
        df[f"pred_{label}"] = pred
        df[f"error_{label}"] = pred - actual            # signed: positive = predicted too long
        df[f"abs_error_{label}"] = np.abs(pred - actual)
    ERRORS_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(ERRORS_FILE, index=False)
    print(f"\nSaved per-woman errors: {ERRORS_FILE}")
    return df


def error_by_regularity(df):
    """Print and save the median absolute error per regularity group."""
    rows = []
    for label, _, _ in CLD_GROUPS:
        sub = df[df["median_CLD_group"] == label]
        rows.append({"median_CLD_group": label, "n_women": len(sub),
                     **{f"median_abs_error_{m}": sub[f"abs_error_{m}"].median()
                        for m in ("mean", "median", "model_skip", "model_s0")}})
    table = pd.DataFrame(rows)
    table.round(3).to_csv(RES_DIR / "error_by_regularity.csv", index=False)
    print("\nMedian absolute error by regularity group (median CLD, days)\n")
    print(table.round(2).to_string(index=False))

    print(f"\nSaved {RES_DIR / 'error_by_regularity.csv'}")


def main():
    mean_file = load("baseline_mean")
    median_file = load("baseline_median")
    model_file = load("model_converged")

    # The three files must describe the same women, in the same order, with the same targets
    for f in (median_file, model_file):
        assert np.array_equal(f["user_ids"], mean_file["user_ids"]), "women are not in the same order"
        assert np.array_equal(f["target"], mean_file["target"]), "held-out targets differ"

    actual = mean_file["target"].astype(float)          # observed length of the held-out last cycle
    predictions = {
        "Mean of past cycles (baseline)": mean_file["pred_skip"][:, DAY],
        "Median of past cycles": median_file["pred_skip"][:, DAY],
        "Model, s >= 0": model_file["pred_skip"][:, DAY],
        "Model, s = 0": model_file["pred_s0"][:, DAY],
    }
    base = predictions["Mean of past cycles (baseline)"]

    rows = []
    for name, pred in predictions.items():
        row = {"method": name, "n_women": len(actual), "RMSE": rmse(pred, actual)}
        if pred is base:
            row.update(delta_rmse_vs_mean=0.0, delta_rmse_ci95_low=np.nan, delta_rmse_ci95_high=np.nan)
        else:
            lo, hi = bootstrap_delta_rmse_ci(pred, base, actual)
            delta = row["RMSE"] - rmse(base, actual)
            row.update(delta_rmse_vs_mean=delta, delta_rmse_ci95_low=lo, delta_rmse_ci95_high=hi)
        rows.append(row)
    table = pd.DataFrame(rows)

    n_skip = int(np.sum(mean_file["target_n_skipped"] > 0))
    print(f"\nHeld-out last cycle, prediction on day {DAY}: {len(actual)} women "
          f"({n_skip} held-out cycles hide a forgotten log)\n")
    for r in table.itertuples():
        ci = ("" if np.isnan(r.delta_rmse_ci95_low) else
              f"   Delta RMSE vs mean {r.delta_rmse_vs_mean:+.2f}  "
              f"(95% CI {r.delta_rmse_ci95_low:+.2f} to {r.delta_rmse_ci95_high:+.2f})")
        print(f"  {r.method:<32} RMSE {r.RMSE:6.2f}{ci}")

    RES_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(RES_DIR / "eval_day0.csv", index=False)
    print(f"\nSaved {RES_DIR / 'eval_day0.csv'}")

    # ---- Day by day (all 61 columns) ----
    evaluate_by_day({
        "Mean of past cycles (baseline)": mean_file["pred_skip"],
        "Median of past cycles": median_file["pred_skip"],
        "Model, s >= 0": model_file["pred_skip"],
        "Model, s = 0": model_file["pred_s0"],
    }, actual)

    # ---- Per woman: errors and median errors by regularity group ----
    errors = save_errors_per_woman(mean_file, median_file, model_file, actual)
    error_by_regularity(errors)


if __name__ == "__main__":
    main()
