"""Exports for the independently trained SEIRV PINN."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ALPHA, COMPARTMENTS


MODEL_NAME = "SEIRV PINN"

# Publication-figure controls. Edit these values to change labels and sizes.
PLOT_LABELS = {
    "time": "Time (Weeks)",
    "infection": "Influenza cases (persons)",
    "training": "Training data",
    "forecast": "Test data",
    "model": "SEIRV (PINN)",
    "boundary": "Forecast boundary",
    "beta": r"$\beta$ value",
}
PLOT_FONT_SIZES = {"axis": 15, "tick": 12, "legend": 11}
TRAINING_SCATTER_COLOR = "#003366"
FORECAST_SCATTER_COLOR = "#2CA25F"
SEIRV_LINE_COLOR = "#F28E2B"


def prediction_frame(data, fit, prediction) -> pd.DataFrame:
    rows = []
    states = prediction["states"]
    for state, code in enumerate(data.state_codes):
        exposure = (
            prediction["beta"][:, state]
            * states[:, state, 0]
            * states[:, state, 2]
        )
        cumulative = np.cumsum(exposure * data.population[:, state])
        for week_index, week in enumerate(data.weeks):
            row = dict(
                model=MODEL_NAME,
                seed=fit.seed,
                season=data.season,
                state_code=code,
                season_week_index=int(week),
                split=data.split_name(week_index),
                population=float(data.population[week_index, state]),
                I_observed_proxy_fraction=float(
                    data.i_obs[week_index, state]
                ),
                I_observed_proxy_persons=float(
                    data.i_obs[week_index, state]
                    * data.population[week_index, state]
                ),
                beta_per_week=float(
                    prediction["beta"][week_index, state]
                ),
                total_pred_fraction=float(
                    states[week_index, state].sum()
                ),
                total_pred_persons=float(
                    states[week_index, state].sum()
                    * data.population[week_index, state]
                ),
                model_inferred_new_exposure_persons=float(
                    exposure[week_index]
                    * data.population[week_index, state]
                ),
                model_inferred_enter_I_persons=float(
                    ALPHA
                    * states[week_index, state, 1]
                    * data.population[week_index, state]
                ),
                model_inferred_cumulative_exposure_persons=float(
                    cumulative[week_index]
                ),
            )
            for compartment, name in enumerate(COMPARTMENTS):
                row[f"{name}_pred_fraction"] = float(
                    states[week_index, state, compartment]
                )
                row[f"{name}_pred_persons"] = float(
                    states[week_index, state, compartment]
                    * data.population[week_index, state]
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _metric_frame_for_indices(
    data, fit, prediction, index: np.ndarray, phase: str
) -> pd.DataFrame:
    rows = []
    observed = data.i_obs[index]
    estimated = prediction["states"][index, :, 2]
    for state, code in enumerate(data.state_codes):
        actual = observed[:, state]
        forecast = estimated[:, state]
        residual = forecast - actual
        mae = float(np.mean(np.abs(residual)))
        rmse = float(np.sqrt(np.mean(np.square(residual))))
        mean_scale = max(float(np.mean(np.abs(actual))), 1.0e-8)
        mape = float(
            100.0
            * np.mean(
                np.abs(residual)
                / np.maximum(np.abs(actual), 1.0e-8)
            )
        )
        denominator = np.sum((actual - actual.mean()) ** 2)
        rows.append(
            dict(
                model=MODEL_NAME,
                seed=fit.seed,
                phase=phase,
                state_code=code,
                n_weeks=int(len(index)),
                MAE_fraction=mae,
                RMSE_fraction=rmse,
                NRMSE_by_observed_mean=float(rmse / mean_scale),
                MAPE_percent=mape,
                Bias_fraction=float(np.mean(residual)),
                R2=(
                    np.nan
                    if denominator <= 0
                    else float(
                        1.0
                        - np.sum(np.square(residual)) / denominator
                    )
                ),
            )
        )
    frame = pd.DataFrame(rows)
    macro = {
        "model": MODEL_NAME,
        "seed": fit.seed,
        "phase": phase,
        "state_code": "MACRO_EQUAL_WEIGHT",
        "n_weeks": int(len(index)),
    }
    for column in [
        "MAE_fraction",
        "RMSE_fraction",
        "NRMSE_by_observed_mean",
        "MAPE_percent",
        "Bias_fraction",
        "R2",
    ]:
        macro[column] = float(frame[column].mean())
    return pd.concat([frame, pd.DataFrame([macro])], ignore_index=True)


def metric_frame(data, fit, prediction) -> pd.DataFrame:
    """Backward-compatible forecast-only table used by comparison scripts."""
    return _metric_frame_for_indices(
        data, fit, prediction, data.test_idx, "forecast"
    )


def all_phase_metric_frame(data, fit, prediction) -> pd.DataFrame:
    """Return training and forecast metrics in one auditable table."""
    return pd.concat(
        [
            _metric_frame_for_indices(
                data, fit, prediction, data.train_idx, "training"
            ),
            _metric_frame_for_indices(
                data, fit, prediction, data.test_idx, "forecast"
            ),
        ],
        ignore_index=True,
    )


def save_plots(data, prediction, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    states = prediction["states"]

    figure, axes = plt.subplots(3, 3, figsize=(16, 12))
    for state, axis in enumerate(axes.flat):
        axis.scatter(
            data.weeks,
            data.i_obs[:, state] * data.population[:, state],
            marker="x",
            color="#111827",
            label="Observed proxy",
        )
        axis.plot(
            data.weeks,
            states[:, state, 2] * data.population[:, state],
            color="#2563EB",
            linewidth=2,
            label=MODEL_NAME,
        )
        axis.axvline(
            int(data.weeks[data.test_idx[0]]) - 0.5,
            color="#4B5563",
            linestyle="--",
        )
        axis.set_title(data.state_codes[state], fontweight="bold")
        axis.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="upper center", ncol=2, frameon=False
    )
    figure.suptitle(
        f"{data.season} independently trained SEIRV PINN",
        fontweight="bold",
    )
    figure.supxlabel("Season week")
    figure.supylabel("ILI infection proxy (persons)")
    figure.tight_layout(rect=(0.03, 0.03, 1.0, 0.94))
    figure.savefig(folder / "I_direct_prediction.png", dpi=240)
    plt.close(figure)

    figure, axes = plt.subplots(3, 3, figsize=(16, 11))
    for state, axis in enumerate(axes.flat):
        axis.plot(
            data.weeks,
            prediction["beta"][:, state],
            color="#2563EB",
            linewidth=2,
        )
        axis.axvline(
            int(data.weeks[data.test_idx[0]]) - 0.5,
            color="#4B5563",
            linestyle="--",
        )
        axis.set_title(data.state_codes[state])
        axis.grid(alpha=0.2)
    figure.suptitle("Learned beta(t)", fontweight="bold")
    figure.tight_layout(rect=(0.03, 0.03, 1.0, 0.95))
    figure.savefig(folder / "beta.png", dpi=240)
    plt.close(figure)


def _finish_region_axis(axis, boundary: float, ylabel: str) -> None:
    axis.axvline(
        boundary,
        color="#6B7280",
        linestyle="--",
        linewidth=1.4,
        label=PLOT_LABELS["boundary"],
    )
    axis.set_xlabel(PLOT_LABELS["time"], fontsize=PLOT_FONT_SIZES["axis"])
    axis.set_ylabel(ylabel, fontsize=PLOT_FONT_SIZES["axis"])
    axis.tick_params(labelsize=PLOT_FONT_SIZES["tick"])
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def save_region_plots(data, prediction, folder: Path) -> None:
    """Save one editable publication-style figure set per region."""
    states = prediction["states"]
    boundary = float(data.weeks[data.test_idx[0]]) - 0.5
    for state, code in enumerate(data.state_codes):
        region = folder / code
        region.mkdir(parents=True, exist_ok=True)

        figure, axis = plt.subplots(figsize=(8.2, 5.4))
        axis.scatter(
            data.weeks[data.train_idx],
            data.i_obs[data.train_idx, state]
            * data.population[data.train_idx, state],
            s=38,
            color=TRAINING_SCATTER_COLOR,
            label=PLOT_LABELS["training"],
            zorder=3,
        )
        axis.scatter(
            data.weeks[data.test_idx],
            data.i_obs[data.test_idx, state]
            * data.population[data.test_idx, state],
            s=38,
            color=FORECAST_SCATTER_COLOR,
            label=PLOT_LABELS["forecast"],
            zorder=3,
        )
        axis.plot(
            data.weeks,
            states[:, state, 2] * data.population[:, state],
            color=SEIRV_LINE_COLOR,
            linestyle="-.",
            linewidth=2.5,
            label=PLOT_LABELS["model"],
        )
        _finish_region_axis(axis, boundary, PLOT_LABELS["infection"])
        axis.grid(alpha=0.16)
        axis.legend(
            frameon=False,
            fontsize=PLOT_FONT_SIZES["legend"],
        )
        figure.tight_layout()
        figure.savefig(region / "I_prediction.png", dpi=300)
        figure.savefig(region / "I_prediction.pdf")
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(8.2, 5.0))
        axis.plot(
            data.weeks,
            prediction["beta"][:, state],
            color=SEIRV_LINE_COLOR,
            linestyle="-.",
            linewidth=2.4,
        )
        _finish_region_axis(axis, boundary, PLOT_LABELS["beta"])
        figure.tight_layout()
        figure.savefig(region / "beta.png", dpi=300)
        figure.savefig(region / "beta.pdf")
        plt.close(figure)


def save_outputs(data, fit, prediction, output_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "weights").mkdir(exist_ok=True)
    (output / "histories").mkdir(exist_ok=True)

    weekly = prediction_frame(data, fit, prediction)
    metrics = metric_frame(data, fit, prediction)
    all_metrics = all_phase_metric_frame(data, fit, prediction)
    weekly.to_csv(output / "weekly_outputs.csv", index=False)
    metrics.to_csv(output / "test_metrics_by_state.csv", index=False)
    all_metrics.to_csv(output / "metrics_training_and_forecast.csv", index=False)
    fit.history.to_csv(
        output / "histories" / "training_history.csv", index=False
    )
    fit.model.save_weights(output / "weights" / "model.weights.h5")
    save_plots(data, prediction, output / "figures")
    save_region_plots(data, prediction, output / "regions")
    return weekly, metrics
