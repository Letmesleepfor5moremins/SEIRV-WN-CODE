"""Exports for the two added ODE baselines."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import COMPARTMENTS


COLORS = {"ODE-SEIR": "#059669", "ODE-SIR": "#D97706"}


def prediction_frame(data, fit):
    rows = []
    for model, states in fit.predictions.items():
        for state, code in enumerate(data.state_codes):
            for index, week in enumerate(data.weeks):
                row = {
                    "model": model, "seed": fit.seed, "season": data.season,
                    "state_code": code, "season_week_index": int(week),
                    "split": data.split_name(index),
                    "population": float(data.population[index, state]),
                    "I_observed_proxy_fraction": float(data.i_obs[index, state]),
                    "I_observed_proxy_persons": float(
                        data.i_obs[index, state] * data.population[index, state]
                    ),
                    "beta_per_week": float(fit.beta[model][state]),
                }
                for compartment, name in enumerate(COMPARTMENTS):
                    value = float(states[index, state, compartment])
                    row[f"{name}_pred_fraction"] = value
                    row[f"{name}_pred_persons"] = value * float(data.population[index, state])
                rows.append(row)
    return pd.DataFrame(rows)


def metric_frame(data, fit):
    rows = []
    for model, states in fit.predictions.items():
        model_rows = []
        for state, code in enumerate(data.state_codes):
            actual = data.i_obs[data.test_idx, state]
            prediction = states[data.test_idx, state, 2]
            residual = prediction - actual
            denominator = np.sum(np.square(actual - actual.mean()))
            model_rows.append({
                "model": model, "seed": fit.seed, "state_code": code,
                "MAE_fraction": float(np.mean(np.abs(residual))),
                "RMSE_fraction": float(np.sqrt(np.mean(np.square(residual)))),
                "Bias_fraction": float(np.mean(residual)),
                "R2": np.nan if denominator <= 0 else float(
                    1.0 - np.sum(np.square(residual)) / denominator
                ),
            })
        frame = pd.DataFrame(model_rows)
        macro = {"model": model, "seed": fit.seed, "state_code": "MACRO_EQUAL_WEIGHT"}
        for column in ("MAE_fraction", "RMSE_fraction", "Bias_fraction", "R2"):
            macro[column] = float(frame[column].mean())
        rows.extend(model_rows)
        rows.append(macro)
    return pd.DataFrame(rows)


def parameter_frame(data, fit):
    return pd.DataFrame([
        {
            "model": model, "seed": fit.seed, "state_code": code,
            "beta_per_week": float(fit.beta[model][state]),
            "optimizer_cost": float(fit.optimizer_cost[model][state]),
            "optimizer_success": bool(fit.optimizer_success[model][state]),
        }
        for model in ("ODE-SEIR", "ODE-SIR")
        for state, code in enumerate(data.state_codes)
    ])


def save_plots(data, fit, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 3, figsize=(16, 12), sharex=True)
    for state, axis in enumerate(axes.flat):
        axis.scatter(
            data.weeks, data.i_obs[:, state] * data.population[:, state],
            marker="x", color="#111827", label="Observed proxy",
        )
        for model, states in fit.predictions.items():
            axis.plot(
                data.weeks, states[:, state, 2] * data.population[:, state],
                color=COLORS[model], linewidth=2, label=model,
            )
        axis.axvline(int(data.weeks[data.test_idx[0]]) - 0.5, color="#4B5563", linestyle="--")
        axis.set_title(data.state_codes[state], fontweight="bold")
        axis.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    figure.suptitle(f"{data.season} ODE baselines", fontweight="bold")
    figure.tight_layout(rect=(0.03, 0.03, 1.0, 0.94))
    figure.savefig(folder / "ode_predictions.png", dpi=240)
    plt.close(figure)


def save_outputs(data, fit, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    weekly = prediction_frame(data, fit)
    metrics = metric_frame(data, fit)
    weekly.to_csv(output / "weekly_outputs.csv", index=False)
    metrics.to_csv(output / "test_metrics_by_state.csv", index=False)
    parameter_frame(data, fit).to_csv(output / "fitted_parameters.csv", index=False)
    save_plots(data, fit, output / "figures")
    return weekly, metrics

