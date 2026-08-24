"""Export adapter for ODE results ported from code20260818-1."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import COMPARTMENTS


COLORS = {"ODE-SEIR": "#059669", "ODE-SIR": "#D97706"}


def prediction_frame(data, results):
    rows = []
    for result in results:
        model = result.model_name
        states = result.prediction["states"]
        beta = result.prediction["beta"]
        for state, code in enumerate(data.state_codes):
            for index, week in enumerate(data.weeks):
                row = {
                    "model": model, "seed": result.seed, "season": data.season,
                    "state_code": code, "season_week_index": int(week),
                    "split": data.split_name(index),
                    "population": float(data.population[index, state]),
                    "I_observed_proxy_fraction": float(data.i_obs[index, state]),
                    "I_observed_proxy_persons": float(
                        data.i_obs[index, state] * data.population[index, state]
                    ),
                    "beta_per_week": float(beta[index, state]),
                }
                for compartment, name in enumerate(COMPARTMENTS):
                    value = float(states[index, state, compartment])
                    row[f"{name}_pred_fraction"] = value
                    row[f"{name}_pred_persons"] = value * float(data.population[index, state])
                rows.append(row)
    return pd.DataFrame(rows)


def metric_frame(data, results):
    rows = []
    for result in results:
        states = result.prediction["states"]
        model_rows = []
        for state, code in enumerate(data.state_codes):
            actual = data.i_obs[data.test_idx, state]
            prediction = states[data.test_idx, state, 2]
            residual = prediction - actual
            denominator = np.sum(np.square(actual - actual.mean()))
            model_rows.append({
                "model": result.model_name, "seed": result.seed, "state_code": code,
                "MAE_fraction": float(np.mean(np.abs(residual))),
                "RMSE_fraction": float(np.sqrt(np.mean(np.square(residual)))),
                "Bias_fraction": float(np.mean(residual)),
                "R2": np.nan if denominator <= 0 else float(
                    1.0 - np.sum(np.square(residual)) / denominator
                ),
            })
        frame = pd.DataFrame(model_rows)
        macro = {
            "model": result.model_name,
            "seed": result.seed,
            "state_code": "MACRO_EQUAL_WEIGHT",
        }
        for column in ("MAE_fraction", "RMSE_fraction", "Bias_fraction", "R2"):
            macro[column] = float(frame[column].mean())
        rows.extend(model_rows)
        rows.append(macro)
    return pd.DataFrame(rows)


def save_outputs(data, results, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    weekly = prediction_frame(data, results)
    metrics = metric_frame(data, results)
    weekly.to_csv(output / "weekly_outputs.csv", index=False)
    metrics.to_csv(output / "test_metrics_by_state.csv", index=False)
    diagnostics = pd.concat([result.diagnostics for result in results], ignore_index=True)
    diagnostics.to_csv(output / "ode_diagnostics.csv", index=False)

    figure, axes = plt.subplots(3, 3, figsize=(16, 12), sharex=True)
    for state, axis in enumerate(axes.flat):
        axis.scatter(
            data.weeks, data.i_obs[:, state] * data.population[:, state],
            marker="x", color="#111827", label="Observed proxy",
        )
        for result in results:
            states = result.prediction["states"]
            axis.plot(
                data.weeks, states[:, state, 2] * data.population[:, state],
                color=COLORS[result.model_name], linewidth=2,
                label=result.model_name,
            )
        axis.axvline(
            int(data.weeks[data.test_idx[0]]) - 0.5,
            color="#4B5563", linestyle="--",
        )
        axis.set_title(data.state_codes[state], fontweight="bold")
        axis.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    figure.suptitle(f"{data.season} ODE baselines from code20260818-1", fontweight="bold")
    figure.tight_layout(rect=(0.03, 0.03, 1.0, 0.94))
    (output / "figures").mkdir(exist_ok=True)
    figure.savefig(output / "figures" / "ode_predictions.png", dpi=240)
    plt.close(figure)
    return weekly, metrics

