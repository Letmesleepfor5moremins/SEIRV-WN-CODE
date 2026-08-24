"""Added four-model comparison; the original compare_runs.py is unchanged."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


KEYS = ["seed", "season", "state_code", "season_week_index", "split"]
SETTING_KEYS = ["season", "start_week", "train_end_week", "end_week"]
MODELS = ("SEIRV-WN PINN", "SEIRV PINN", "ODE-SEIR", "ODE-SIR")
COLORS = {
    "SEIRV-WN PINN": "#D73027", "SEIRV PINN": "#2563EB",
    "ODE-SEIR": "#059669", "ODE-SIR": "#D97706",
}


def _seed_dirs(root):
    result = {}
    for folder in Path(root).glob("seed_*"):
        if folder.is_dir():
            try:
                result[int(folder.name.removeprefix("seed_"))] = folder
            except ValueError:
                pass
    return result


def _load(folder):
    paths = [
        folder / "weekly_outputs.csv", folder / "test_metrics_by_state.csv",
        folder / "run_settings.json",
    ]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    return pd.read_csv(paths[0]), pd.read_csv(paths[1]), json.loads(paths[2].read_text(encoding="utf-8"))


def _validate_settings(settings):
    reference = settings[0]["data"]
    differences = {
        f"source_{source}.{key}": (reference.get(key), item["data"].get(key))
        for source, item in enumerate(settings[1:], start=1)
        for key in SETTING_KEYS
        if item["data"].get(key) != reference.get(key)
    }
    if differences:
        raise ValueError(f"Four-model settings differ: {differences}")


def _validate_weekly(frames):
    combined = pd.concat(frames, ignore_index=True)
    if set(combined.model.unique()) != set(MODELS):
        raise ValueError(f"Expected {MODELS}, found {sorted(combined.model.unique())}")
    if combined.duplicated(["model", *KEYS]).any():
        raise ValueError("Duplicate model-state-week rows.")
    reference = combined[combined.model.eq(MODELS[0])][KEYS + ["I_observed_proxy_fraction", "population"]]
    for model in MODELS[1:]:
        candidate = combined[combined.model.eq(model)][KEYS + ["I_observed_proxy_fraction", "population"]]
        joined = reference.merge(candidate, on=KEYS, how="outer", suffixes=("_a", "_b"), indicator=True)
        if not joined["_merge"].eq("both").all():
            raise ValueError(f"{model} state/weeks differ.")
        for column in ("I_observed_proxy_fraction", "population"):
            if not np.allclose(joined[f"{column}_a"], joined[f"{column}_b"], rtol=0, atol=1.0e-8):
                raise ValueError(f"{model} uses different {column}.")
    return combined


def _plot(combined, seed, folder):
    selected = combined[combined.seed.eq(seed)]
    figure, axes = plt.subplots(3, 3, figsize=(17, 12), sharex=True)
    for code, axis in zip(sorted(selected.state_code.unique()), axes.flat):
        state = selected[selected.state_code.eq(code)]
        observed = state.drop_duplicates("season_week_index").sort_values("season_week_index")
        axis.scatter(observed.season_week_index, observed.I_observed_proxy_persons, marker="x", color="#111827", label="Observed proxy")
        for model in MODELS:
            rows = state[state.model.eq(model)].sort_values("season_week_index")
            axis.plot(rows.season_week_index, rows.I_pred_persons, linewidth=2, color=COLORS[model], label=model)
        first_test = int(observed.loc[observed.split.eq("test"), "season_week_index"].min())
        axis.axvline(first_test - 0.5, color="#4B5563", linestyle="--")
        axis.set_title(code, fontweight="bold")
        axis.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
    figure.suptitle(f"Four-model comparison, seed {seed}", fontweight="bold")
    figure.tight_layout(rect=(0.03, 0.03, 1.0, 0.94))
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"comparison_seed_{seed}.png", dpi=240)
    plt.close(figure)


def compare_run_folders(seirv_wn_run, seirv_run, ode_run, output_dir=None):
    roots = [Path(seirv_wn_run), Path(seirv_run), Path(ode_run)]
    maps = [_seed_dirs(root) for root in roots]
    seed_sets = [set(mapping) for mapping in maps]
    if not seed_sets[0] or any(item != seed_sets[0] for item in seed_sets[1:]):
        raise ValueError(f"Runs must contain identical seeds: {seed_sets}")
    seeds = sorted(seed_sets[0])
    output = Path(output_dir) if output_dir else Path(__file__).resolve().parent / "comparison_results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    weekly_frames, metric_frames = [], []
    for seed in seeds:
        loaded = [_load(mapping[seed]) for mapping in maps]
        _validate_settings([item[2] for item in loaded])
        weekly_frames.append(_validate_weekly([item[0] for item in loaded]))
        metric_frames.extend(item[1] for item in loaded)
    weekly = pd.concat(weekly_frames, ignore_index=True)
    metrics = pd.concat(metric_frames, ignore_index=True)
    weekly.to_csv(output / "all_models_weekly_outputs.csv", index=False)
    metrics.to_csv(output / "test_metrics_by_state_and_seed.csv", index=False)
    macro = metrics[metrics.state_code.eq("MACRO_EQUAL_WEIGHT")]
    ranking = macro.groupby("model", as_index=False).agg(
        seed_count=("seed", "nunique"),
        mean_test_MAE_fraction=("MAE_fraction", "mean"),
        mean_test_RMSE_fraction=("RMSE_fraction", "mean"),
        mean_test_R2=("R2", "mean"),
    ).sort_values("mean_test_RMSE_fraction").reset_index(drop=True)
    ranking.insert(0, "rank_by_mean_test_RMSE", np.arange(1, len(ranking) + 1))
    ranking.to_csv(output / "model_ranking_by_test_RMSE.csv", index=False)
    for seed in seeds:
        _plot(weekly, seed, output / "figures")
    return output

