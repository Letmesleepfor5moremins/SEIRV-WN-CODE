"""Compare completed independent SEIRV-WN and SEIRV run folders."""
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
DATA_SETTING_KEYS = ["season", "start_week", "train_end_week", "end_week"]


def _seed_directories(run_folder: Path) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for folder in run_folder.glob("seed_*"):
        if folder.is_dir():
            try:
                seed = int(folder.name.removeprefix("seed_"))
            except ValueError:
                continue
            result[seed] = folder
    return result


def _load_seed(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    weekly_path = folder / "weekly_outputs.csv"
    metrics_path = folder / "test_metrics_by_state.csv"
    settings_path = folder / "run_settings.json"
    for path in (weekly_path, metrics_path, settings_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing comparison input: {path}")
    weekly = pd.read_csv(weekly_path)
    metrics = pd.read_csv(metrics_path)
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    return weekly, metrics, settings


def _check_same_experiment(
    wn_weekly: pd.DataFrame,
    seirv_weekly: pd.DataFrame,
    wn_settings: dict,
    seirv_settings: dict,
) -> None:
    wn_data = wn_settings["data"]
    seirv_data = seirv_settings["data"]
    differences = {
        key: (wn_data.get(key), seirv_data.get(key))
        for key in DATA_SETTING_KEYS
        if wn_data.get(key) != seirv_data.get(key)
    }
    if differences:
        raise ValueError(
            "The two runs use different time windows and cannot be compared "
            f"directly: {differences}"
        )

    required = set(KEYS + ["I_observed_proxy_fraction", "population"])
    for model_name, frame in (
        ("SEIRV-WN", wn_weekly),
        ("SEIRV", seirv_weekly),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{model_name} output is missing {sorted(missing)}")
        if frame.duplicated(KEYS).any():
            raise ValueError(f"{model_name} output contains duplicate keys.")

    joined = wn_weekly[KEYS + ["I_observed_proxy_fraction", "population"]].merge(
        seirv_weekly[KEYS + ["I_observed_proxy_fraction", "population"]],
        on=KEYS,
        how="outer",
        suffixes=("_wn", "_seirv"),
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("The two runs do not contain identical weeks/states.")
    for column in ("I_observed_proxy_fraction", "population"):
        if not np.allclose(
            joined[f"{column}_wn"], joined[f"{column}_seirv"], rtol=0, atol=1e-9
        ):
            raise ValueError(f"The two runs use different {column} values.")


def _plot_seed(combined: pd.DataFrame, seed: int, output: Path) -> None:
    selected = combined[combined.seed.eq(seed)]
    states = sorted(selected.state_code.unique())
    if len(states) != 9:
        raise ValueError(f"Expected 9 states, found {len(states)} for seed {seed}.")

    figure, axes = plt.subplots(3, 3, figsize=(16, 12), sharex=True)
    colors = {"SEIRV-WN PINN": "#D73027", "SEIRV PINN": "#2563EB"}
    for code, axis in zip(states, axes.flat):
        state = selected[selected.state_code.eq(code)]
        observed = state.drop_duplicates("season_week_index").sort_values(
            "season_week_index"
        )
        axis.scatter(
            observed.season_week_index,
            observed.I_observed_proxy_persons,
            marker="x",
            color="#111827",
            label="Observed proxy",
            zorder=3,
        )
        for model_name, model_rows in state.groupby("model"):
            model_rows = model_rows.sort_values("season_week_index")
            axis.plot(
                model_rows.season_week_index,
                model_rows.I_pred_persons,
                linewidth=2,
                color=colors.get(model_name),
                label=model_name,
            )
        first_test = int(observed.loc[observed.split.eq("test"), "season_week_index"].min())
        axis.axvline(first_test - 0.5, color="#4B5563", linestyle="--")
        axis.set_title(code, fontweight="bold")
        axis.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    figure.suptitle(
        f"Independent direct PINN forecasts, seed {seed}", fontweight="bold"
    )
    figure.supxlabel("Season week")
    figure.supylabel("ILI infection proxy (persons)")
    figure.tight_layout(rect=(0.03, 0.03, 1.0, 0.94))
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"comparison_seed_{seed}.png", dpi=240)
    plt.close(figure)


def compare_run_folders(
    seirv_wn_run: str | Path,
    seirv_run: str | Path,
    output_dir: str | Path | None = None,
) -> Path:
    """Validate comparability, combine outputs, rank test RMSE, and plot."""
    wn_root = Path(seirv_wn_run)
    seirv_root = Path(seirv_run)
    wn_seeds = _seed_directories(wn_root)
    seirv_seeds = _seed_directories(seirv_root)
    common_seeds = sorted(set(wn_seeds) & set(seirv_seeds))
    if not common_seeds:
        raise ValueError("No common completed seed folders were found.")
    if set(wn_seeds) != set(seirv_seeds):
        raise ValueError(
            "Runs must contain exactly the same seeds. "
            f"SEIRV-WN={sorted(wn_seeds)}, SEIRV={sorted(seirv_seeds)}"
        )

    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = Path(__file__).resolve().parent / "comparison_results" / stamp
    else:
        output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    weekly_frames: list[pd.DataFrame] = []
    metric_frames: list[pd.DataFrame] = []
    for seed in common_seeds:
        wn_weekly, wn_metrics, wn_settings = _load_seed(wn_seeds[seed])
        seirv_weekly, seirv_metrics, seirv_settings = _load_seed(
            seirv_seeds[seed]
        )
        _check_same_experiment(
            wn_weekly, seirv_weekly, wn_settings, seirv_settings
        )
        weekly_frames.extend([wn_weekly, seirv_weekly])
        metric_frames.extend([wn_metrics, seirv_metrics])

    weekly = pd.concat(weekly_frames, ignore_index=True)
    metrics = pd.concat(metric_frames, ignore_index=True)
    weekly.to_csv(output / "all_models_weekly_outputs.csv", index=False)
    metrics.to_csv(output / "test_metrics_by_state_and_seed.csv", index=False)

    macro = metrics[metrics.state_code.eq("MACRO_EQUAL_WEIGHT")]
    ranking = (
        macro.groupby("model", as_index=False)
        .agg(
            seed_count=("seed", "nunique"),
            mean_test_MAE_fraction=("MAE_fraction", "mean"),
            mean_test_RMSE_fraction=("RMSE_fraction", "mean"),
            sd_test_RMSE_fraction=("RMSE_fraction", "std"),
            mean_test_R2=("R2", "mean"),
        )
        .sort_values("mean_test_RMSE_fraction")
        .reset_index(drop=True)
    )
    ranking.insert(0, "rank_by_mean_test_RMSE", np.arange(1, len(ranking) + 1))
    ranking.to_csv(output / "model_ranking_by_test_RMSE.csv", index=False)

    for seed in common_seeds:
        _plot_seed(weekly, seed, output / "figures")

    summary = {
        "seirv_wn_run": str(wn_root.resolve()),
        "seirv_run": str(seirv_root.resolve()),
        "common_seeds": common_seeds,
        "selection_or_validation_performed": False,
        "ranking_uses_test_labels_after_training": True,
        "winner": str(ranking.iloc[0]["model"]),
        "winner_mean_test_RMSE_fraction": float(
            ranking.iloc[0]["mean_test_RMSE_fraction"]
        ),
    }
    (output / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seirv_wn_run", type=Path)
    parser.add_argument("seirv_run", type=Path)
    parser.add_argument("--output-dir", type=Path)
    arguments = parser.parse_args()
    result = compare_run_folders(
        arguments.seirv_wn_run, arguments.seirv_run, arguments.output_dir
    )
    print(f"Comparison written to: {result.resolve()}")
