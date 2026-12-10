#!/usr/bin/env python3
"""
Create one reproducible dataset with simulated missed period logs.

Why: the Marquette data were charted daily by study participants, so they contain
(almost) no missed periods. The paper's model is built for app data where people
forget to log a period, which merges two (or more) real cycles into one long
observed cycle (Figure 1 of the paper). We simulate that artefact on top of the
real cycle lengths so that we know the ground truth.

How (same generative story as the paper's model):
  * each person i gets a personal "forget to log a period" probability pi_i ~ Beta(2, 20)
    (mean 0.09; these are the starting values the authors give the model before training,
    Supplementary Appendix "Implementation details", chosen to reflect that skipping is rare);
  * walking through her real cycles in order, every period after the first one is
    independently left unlogged with probability pi_i;
  * an unlogged period merges the cycle it starts into the previous observed cycle, so an
    observed cycle is the sum of 1 + s real cycles, with s ~ Geometric (P(s) = (1-pi) pi^s).

After simulating, women with fewer than MIN_OBSERVED_CYCLES observed cycles are removed
(same rule as in cleaning, and as in the paper: at least 2 history cycles + 1 held-out cycle).

Input: my_data/final_data.csv
Output: my_data/simulated_skips.csv with one row per *observed* cycle:
    client_id, obs_index, observed_length, n_skipped, true_lengths ("27+35"),
    first_true_length (length of the real cycle that started the observed cycle), pi_true
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
IN_FILE = DATA_DIR / "final_data.csv"
OUT_FILE = DATA_DIR / "simulated_skips.csv"
MIN_OBSERVED_CYCLES = 3


def simulate(batch: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for cid, d in batch.sort_values(["client_id", "cycle_number"]).groupby("client_id", sort=True):
        lengths = d["cycle_length"].to_numpy()
        pi = rng.beta(2.0, 20.0)
        # logged[j] says whether the period that STARTS real cycle j was logged (first one always is)
        logged = np.ones(len(lengths), dtype=bool)
        logged[1:] = rng.random(len(lengths) - 1) >= pi
        starts = np.flatnonzero(logged)
        ends = np.append(starts[1:], len(lengths))
        for k, (s0, s1) in enumerate(zip(starts, ends)):
            parts = lengths[s0:s1]
            rows.append({
                "client_id": cid,
                "obs_index": k + 1,
                "observed_length": int(parts.sum()),
                "n_skipped": int(len(parts) - 1),
                "true_lengths": "+".join(map(str, parts)),
                "first_true_length": int(parts[0]),
                "pi_true": pi,
            })
    return pd.DataFrame(rows)


def filter_cycles_below_threshold(sim: pd.DataFrame, min_cycles: int) -> pd.DataFrame:
    """Remove women whose number of OBSERVED cycles fell below min_cycles after merging."""
    n_obs = sim.groupby("client_id")["obs_index"].transform("size")
    return sim[n_obs >= min_cycles].reset_index(drop=True)


def main() -> None:
    data = pd.read_csv(IN_FILE)
    sim_all = simulate(data)
    sim = filter_cycles_below_threshold(sim_all, MIN_OBSERVED_CYCLES)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    sim.to_csv(OUT_FILE, index=False)

    n_before = sim_all["client_id"].nunique()
    n_after = sim["client_id"].nunique()
    removed = sorted(set(sim_all["client_id"]) - set(sim["client_id"]))
    print(f"{len(sim_all)} simulated cycles compared to {len(data)} original ones; "
          f"{(sim_all.n_skipped > 0).mean():.1%} contain at least one skipped period")
    print(f"removed {n_before - n_after} women with fewer than {MIN_OBSERVED_CYCLES} observed cycles: {removed}")
    print(f"kept {n_after} women, {len(sim)} observed cycles; "
          f"last observed cycle contains a skip for {(sim.groupby('client_id').n_skipped.last() > 0).sum()} women")


if __name__ == "__main__":
    main()