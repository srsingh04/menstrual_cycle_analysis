#!/usr/bin/env python3
"""Clean raw_menstrual_data.csv and write the final dataset and reports."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
RAW_FILE = DATA_DIR / "raw_menstrual_data.csv"
FINAL_FILE = DATA_DIR / "final_data.csv"
LOG_DIR = DATA_DIR / "log"

COLUMNS = {
    "ClientID": "client_id",
    "CycleNumber": "cycle_number",
    "LengthofCycle": "cycle_length",
    "EstimatedDayofOvulation": "ovulation_day",
    "LengthofMenses": "menses_length",
    "UnusualBleeding": "unusual_bleeding",
    "Age": "age",
    "BMI": "bmi",
}
MIN_LEN, MAX_LEN = 15, 90
MAX_MENSES = 10


def median_cld(lengths: np.ndarray) -> float:
    """Median absolute difference between consecutive cycle lengths (Li et al. 2020)."""
    if len(lengths) < 2:
        return np.nan
    return float(np.median(np.abs(np.diff(lengths))))


def main(min_cycles: int) -> None:
    # Read only the columns used by the cleaning and summary steps.
    source_columns = pd.read_csv(RAW_FILE, encoding="utf-8-sig", nrows=0).columns
    raw = pd.read_csv(
        RAW_FILE, usecols=list(COLUMNS), dtype=str, encoding="utf-8-sig", keep_default_na=False
    )
    log = {
        "source_file": RAW_FILE.name,
        "min_cycles_per_user": min_cycles,
        "raw_rows": len(raw),
        "raw_columns": len(source_columns),
    }
    # Treat empty and whitespace-only cells as missing values.
    df = raw[list(COLUMNS)].apply(lambda column: column.str.strip())
    df = df.replace("", np.nan).rename(columns=COLUMNS)
    log["raw_users"] = int(df["client_id"].nunique())

    # Treat unparseable numbers as missing values.
    numeric_columns = df.columns.drop("client_id")
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    assert df["cycle_length"].notna().all() and df["cycle_number"].notna().all()

    # Fill in each participant's age and BMI across their cycles.
    for col in ("age", "bmi"):
        df[col] = df.groupby("client_id")[col].transform(lambda s: s.ffill().bfill())
        log[f"users_missing_{col}"] = int(df.groupby("client_id")[col].first().isna().sum())

    # Keep the first entry for each cycle and put cycles in order.
    raw_rows = len(df)
    df = df.drop_duplicates(subset=["client_id", "cycle_number"])
    log["duplicate_rows_removed"] = raw_rows - len(df)
    df = df.sort_values(["client_id", "cycle_number"]).reset_index(drop=True)
    expected_cycle_number = df.groupby("client_id").cumcount() + 1
    numbering_gap = df["cycle_number"].ne(expected_cycle_number)
    log["users_with_numbering_gaps"] = int(df.loc[numbering_gap, "client_id"].nunique())
    valid_length = df["cycle_length"].between(MIN_LEN, MAX_LEN)
    log["cycles_outside_15_90_days_removed"] = int((~valid_length).sum())
    df = df[valid_length].copy()

    # Flag long periods and validate estimated ovulation days.
    df["flag_long_menses"] = df["menses_length"] > MAX_MENSES
    valid_ovulation = df["ovulation_day"].between(1, df["cycle_length"] - 1)
    log["cycles_flagged_menses_gt_10_days"] = int(df["flag_long_menses"].sum())
    log["ovulation_days_out_of_range_set_missing"] = int((df["ovulation_day"].notna() & ~valid_ovulation).sum())
    df.loc[~valid_ovulation, "ovulation_day"] = np.nan

    # Include participants who have enough cycles after cleaning.
    df["n_cycles_user"] = df.groupby("client_id")["cycle_length"].transform("size")
    cohort = df[df["n_cycles_user"] >= min_cycles].copy()
    integer_columns = ["cycle_length", "cycle_number"]
    cohort[integer_columns] = cohort[integer_columns].astype(int)
    log["users_after_cleaning"] = int(df["client_id"].nunique())
    log["cycles_after_cleaning"] = len(df)
    log["cohort_users"] = int(cohort["client_id"].nunique())
    log["cohort_cycles"] = len(cohort)
    log["users_removed_too_few_cycles"] = log["users_after_cleaning"] - log["cohort_users"]
    log["cycles_removed_too_few_cycles"] = log["cycles_after_cleaning"] - log["cohort_cycles"]

    per_user = cohort.groupby("client_id").agg(
        n_cycles=("cycle_length", "size"),
        age=("age", "first"),
        bmi=("bmi", "first"),
        sd_len=("cycle_length", "std"),
    )
    per_user["median_cld"] = cohort.groupby("client_id")["cycle_length"].apply(lambda s: median_cld(s.to_numpy()))

    def fmt(x):
        x = pd.Series(x).dropna()
        return f"{x.mean():.2f} ± {x.std():.2f}, median {x.median():.2f} (n={len(x)})"

    summary = pd.DataFrame({
        "statistic": ["Users", "Cycles", "Cycles per user", "Cycle length (days)",
                      "Within-user SD of cycle length (days)",
                      "Median cycle length difference per user (days)",
                      "Menses length (days)", "Age (years)", "BMI"],
        "value": [str(len(per_user)), str(len(cohort)), fmt(per_user["n_cycles"]),
                  fmt(cohort["cycle_length"]), fmt(per_user["sd_len"]), fmt(per_user["median_cld"]),
                  fmt(cohort["menses_length"]), fmt(per_user["age"]), fmt(per_user["bmi"])],
    })
    LOG_DIR.mkdir(exist_ok=True)
    cohort.to_csv(FINAL_FILE, index=False)
    summary.to_csv(LOG_DIR / "cohort_summary.csv", index=False)
    with (LOG_DIR / "cleaning_log.json").open("w", encoding="utf-8") as log_file:
        json.dump(log, log_file, indent=2)
        log_file.write("\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-cycles", type=int, default=3)
    main(parser.parse_args().min_cycles)
