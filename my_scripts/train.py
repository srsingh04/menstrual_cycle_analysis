#!/usr/bin/env python3
"""
Train the paper's model on the history cycles and predict each person's held-out LAST cycle.

    python my_scripts/train.py

Data: the single simulated dataset in my_data/simulated_skips.csv.
For each woman, all observed cycles but the last are the
history (training data); the last observed cycle is held out and never seen in training.

Predictions (for every "current day" d = 0..60 of the held-out cycle, as in the paper):
  baseline_mean        mean of the woman's past observed cycles (the assignment's naive baseline)
  baseline_median      median of the woman's past observed cycles (less pulled up by a missed log)
  model_converged    the paper's model (hierarchical Poisson with skipped cycles), authors' code,
                       the paper's settings (Supplementary Appendix): starting prior kappa 180,
                       gamma 6, alpha 2, beta 20; S = 10; M = 1000 Monte Carlo samples; Adam lr 0.01.

Stopping rule. The paper's rule (relative loss change < 1e-3 between two epochs) compares two
noisy Monte Carlo losses and fires after a few epochs, before the forgetting rate has settled.
Instead, training runs in windows of 100 epochs and stops when the hyperparameters have stopped
changing between two consecutive windows. Because of the Monte Carlo noise the values wobble
from epoch to epoch, so "not changing" is judged on the AVERAGE over each window, in units
that mean something:
    population mean cycle length (kappa / gamma)                changes by < 0.05 days
    between-person SD of cycle length (sqrt(kappa) / gamma)      changes by < 0.02 days
    population mean forgetting probability (alpha / (alpha+beta)) changes by < 0.001
with at most 3000 epochs.

The paper's model gives two predictions: "skip" integrates over the possibility that the next
period will not be logged (s >= 0, the paper's main model) and "s0" assumes it will be (s = 0).

Per-person predictions are written to data/processed/predictions/ (not committed: they
contain the held-out cycle lengths). Hyperparameters and training curves go to results/.
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "prediction"))
from poisson_with_skipped_cycles_models import hierarchical_poisson_with_skipped_cycles_model  # noqa: E402

SIMULATED_FILE = ROOT / "my_data" / "simulated_skips.csv"
PRED_DIR = ROOT / "data" / "processed" / "predictions"
RES_DIR = ROOT / "results" / "tables"
DAYS = np.arange(0, 61)
X_PREDICT_MAX = 150

TAG = "skips"
SEED = 0   # training / prediction Monte Carlo seed (fixed for reproducibility)

# The paper's settings (Supplementary Appendix, "Implementation details"):
#   u0 = [kappa0 = 180, gamma0 = 6, alpha0 = 2, beta0 = 20], S = 10, M = 1000 (inference and prediction),
#   Adam, learning rate 0.01.
# Batch size is not given in the paper; 100 is the value in the repository's config file.

PAPER_CONFIG = dict(kappa=180, gamma=6, alpha=2, beta=20, s_max=10)
TRAINING_SETTINGS = dict(criterion="nll_mc_per_individual", M=(1, 1000), batch_size=100, loss_epsilon=1e-12)
PREDICTION_CONFIG = dict(M=(1, 1000), s_predict=10)

# Window stopping rule
WINDOW = 100          # epochs per window
MAX_EPOCHS = 3000
TOLERANCE = {"mean_length": 0.05, "sd_length": 0.02, "mean_pi": 0.001}
MIN_OBSERVED_CYCLES = 3   # at least 2 history cycles + 1 held-out cycle


def load_skips():
    fields = ["client_id", "obs_index", "observed_length", "n_skipped", "first_true_length"]
    path = SIMULATED_FILE if SIMULATED_FILE.is_file() else SIMULATED_FILE.parent / "skips" / SIMULATED_FILE.name
    cycles = pd.read_csv(path, usecols=fields, dtype={"client_id": str})
    if cycles[fields].isna().any().any() or cycles.duplicated(["client_id", "obs_index"]).any():
        raise ValueError("Simulated cycle records must have complete fields and unique observation indices per participant.")
    cycles = cycles.sort_values(["client_id", "obs_index"])
    has_history = cycles.groupby("client_id")["obs_index"].transform("size") >= MIN_OBSERVED_CYCLES
    cycles = cycles[has_history]
    if cycles.empty or (cycles["observed_length"] <= 0).any():
        raise ValueError(f"Training requires positive cycle lengths and at least {MIN_OBSERVED_CYCLES} "
                         "observed cycles per participant.")

    targets = cycles.groupby("client_id", sort=False).tail(1)
    history = cycles.drop(index=targets.index).groupby("client_id", sort=False)
    histories = [group["observed_length"].to_numpy() for _, group in history]
    n_history = np.array([len(lengths) for lengths in histories])
    padded_history = np.full((len(histories), n_history.max()), np.nan)
    for row, lengths in zip(padded_history, histories):
        row[:len(lengths)] = lengths
    return SimpleNamespace(
        histories=histories, padded_history=padded_history, n_history=n_history,
        user_ids=targets["client_id"].to_numpy(dtype=str), target=targets["observed_length"].to_numpy(),
        target_n_skipped=targets["n_skipped"].to_numpy(),
        target_first_true=targets["first_true_length"].to_numpy(),
        history_n_skipped=[group["n_skipped"].to_numpy() for _, group in history],
    )


class RaggedPoissonSkipModel(hierarchical_poisson_with_skipped_cycles_model):
    def data_loglik_per_individual(self, x, s_max=None, log_normalized=False):
        valid = x.isfinite()
        if self.lambdas.shape[0] == 1:
            # Shared Monte Carlo draws let us evaluate each distinct cycle length once.
            lengths, inverse = torch.unique(x[valid], return_inverse=True)
            loglik = self.data_loglik_per_observation(lengths[None, :], s_max, log_normalized=True)[0]
            person = valid.nonzero(as_tuple=True)[0]
            totals = loglik.new_zeros((x.shape[0], loglik.shape[-1]))
            return totals.index_add(0, person, loglik[inverse])

        loglik = self.data_loglik_per_observation(x.masked_fill(~valid, 0), s_max, log_normalized=True)
        return loglik.masked_fill(~valid[..., None], 0).sum(dim=1)


def summarise(u):
    """kappa, gamma, alpha, beta (one row per epoch) -> population quantities in interpretable units."""
    u = np.asarray(u, dtype=float)
    return {"mean_length": u[:, 0] / u[:, 1],
            "sd_length": np.sqrt(u[:, 0]) / u[:, 1],
            "mean_pi": u[:, 2] / (u[:, 2] + u[:, 3])}


def fit_until_stable(model, X, opt):
    """Train in windows of WINDOW epochs; stop when the window averages stop changing."""
    curve_u, curve_loss, prev = [], [], None
    while len(curve_u) < MAX_EPOCHS:
        # The same optimizer object is reused, so Adam keeps its state between windows.
        model.fit(X, opt, n_epochs=WINDOW, **TRAINING_SETTINGS)
        curve_u += [np.asarray(v, dtype=float) for v in model.training_u_values]
        curve_loss += [float(v) for v in model.training_loss_values]
        now = {k: float(v.mean()) for k, v in summarise(model.training_u_values).items()}
        if prev is not None:
            change = {k: abs(now[k] - prev[k]) for k in now}
            print(f"  epochs {len(curve_u)}: window-average change "
                  + ", ".join(f"{k} {change[k]:.4f}" for k in change), flush=True)
            if all(change[k] < TOLERANCE[k] for k in change):
                break
        prev = now
    return np.array(curve_u), curve_loss


def baselines(data):
    h = data.histories
    preds = {
        "baseline_mean": np.array([x.mean() for x in h]),
        "baseline_median": np.array([np.median(x) for x in h]),
    }
    return {k: {"pred_skip": np.repeat(v[:, None], len(DAYS), 1)} for k, v in preds.items()}


def run_authors(data, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = data.padded_history
    model = RaggedPoissonSkipModel(**PAPER_CONFIG)
    opt = optim.Adam(model.parameters(), lr=0.01)
    t0 = time.time()
    curve_u, curve_loss = fit_until_stable(model, X, opt)
    fit_time = time.time() - t0
    predictions = {"pred_skip": [], "pred_s0": [], "p_skip_by_day": []}
    for start in range(0, len(X), 12):
        batch = X[start:start + 12]
        # Reuse the same Monte Carlo draws across prediction batches.
        for name, s_pred in (("pred_skip", PREDICTION_CONFIG["s_predict"]), ("pred_s0", 0)):
            torch.manual_seed(seed + 1000)
            result = model.predict(batch, s_predict=s_pred, M=PREDICTION_CONFIG["M"], x_predict_max=X_PREDICT_MAX,
                                   posterior_type="mean", day_range=DAYS)
            predictions[name].append(result["mean"])
        torch.manual_seed(seed + 2000)
        ps = model.estimate_posterior_skipping_prob_per_day_per_individual(
            batch, PREDICTION_CONFIG["s_predict"], PREDICTION_CONFIG["M"], day_range=DAYS.astype(float), posterior_type="pmf")
        predictions["p_skip_by_day"].append(1 - ps["pmf"][..., 0].numpy())
    out = {name: np.concatenate(batches) for name, batches in predictions.items()}
    u = model.get_hyperparameters()
    info = {"kappa": float(u[0]), "gamma": float(u[1]), "alpha": float(u[2]), "beta": float(u[3]),
            "prior_mean_lambda": float(u[0] / u[1]), "prior_sd_lambda": float(np.sqrt(u[0]) / u[1]),
            "prior_mean_pi": float(u[2] / (u[2] + u[3])), "epochs": int(len(curve_u)),
            "fit_seconds": fit_time,
            "curve_hyper": curve_u.tolist(),
            "curve_loss": curve_loss}
    return out, info


def save(tag, model_name, data, out):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {"user_ids": data.user_ids, "target": data.target, "n_history": data.n_history, **out}
    if data.target_n_skipped is not None:
        arrays.update(target_n_skipped=data.target_n_skipped, target_first_true=data.target_first_true,
                      history_has_skip=np.array([int(np.any(h > 0)) for h in data.history_n_skipped]))
    np.savez_compressed(PRED_DIR / f"{tag}__{model_name}.npz", **arrays)


def main():
    data = load_skips()
    print(f"\n=== {TAG}: {len(data.target)} people, {data.n_history.sum()} history cycles ===", flush=True)
    for name, out in baselines(data).items():
        save(TAG, name, data, out)
    out, info = run_authors(data, seed=SEED)
    save(TAG, "model_converged", data, out)
    print(f"  model_converged: epochs={info['epochs']} kappa={info['kappa']:.1f} gamma={info['gamma']:.2f} "
          f"alpha={info['alpha']:.3f} beta={info['beta']:.1f} ({info['fit_seconds']:.0f}s)", flush=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / f"fit_info__{TAG}.json", "w") as f:
        json.dump({"model_converged": info}, f)


if __name__ == "__main__":
    main()