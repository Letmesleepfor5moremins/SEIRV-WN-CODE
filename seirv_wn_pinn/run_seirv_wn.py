"""Run only the standalone SEIRV-WN PINN."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import (
    DATA,
    FEATURE_PATH,
    FIXED_BETA_REFERENCE_PATH,
    FIXED_WEEKLY_PARAMETERS,
    LATENT_PRIOR_PATH,
    MODEL,
    RESULTS_ROOT,
    SEASON_TO_LODES_YEAR,
    SMOOTHED_I_PATH,
    TRAINING,
    DataConfig,
    ModelConfig,
    TrainingConfig,
)
from .data import load_experiment_data
from .graph import weight_matrix
from .reporting import save_outputs
from .training import direct_prediction, train_seirv_wn


def run_experiment(
    seeds=(2026,),
    output_dir=None,
    quick: bool = False,
    smoothed_i=SMOOTHED_I_PATH,
    features=FEATURE_PATH,
    latent_priors=LATENT_PRIOR_PATH,
    fixed_beta_reference=FIXED_BETA_REFERENCE_PATH,
    data_config: DataConfig = DATA,
    model_config: ModelConfig = MODEL,
    training_config: TrainingConfig = TRAINING,
    run_name: str | None = None,
) -> Path:
    """Train SEIRV-WN only and return the timestamped run folder."""
    data = load_experiment_data(
        smoothed_i,
        features,
        latent_prior_path=latent_priors,
        config=data_config,
        fixed_beta_reference_path=fixed_beta_reference,
        require_fixed_beta_reference=True,
    )
    train_population = np.mean(
        data.population[data.train_idx], axis=0
    )
    graph = weight_matrix(
        order=data.state_codes,
        season=data.season,
        population=train_population,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    label = run_name or (
        f"{data_config.season}_w{data_config.start_week}-"
        f"{data_config.end_week}_train{data_config.train_end_week}"
    )
    safe_label = "".join(
        character
        if character.isalnum() or character in "-_"
        else "-"
        for character in label
    ).strip("-")
    root = Path(output_dir) if output_dir else RESULTS_ROOT
    output = root / f"{timestamp}_{safe_label}"
    output.mkdir(parents=True, exist_ok=False)

    for seed in seeds:
        config = replace(training_config, seed=int(seed))
        fit = train_seirv_wn(
            data,
            graph,
            model_config=model_config,
            training_config=config,
            quick=quick,
        )
        prediction = direct_prediction(fit, data)
        seed_dir = output / f"seed_{int(seed)}"
        weekly, metrics = save_outputs(
            data, fit, prediction, seed_dir
        )
        migration = pd.read_csv(
            seed_dir / "migration_weekly.csv"
        )
        test_migration = migration[migration.split.eq("test")]
        macro = metrics[
            metrics.state_code.eq("MACRO_EQUAL_WEIGHT")
        ].iloc[0]
        valid_beta_fixed_prior = (
            weekly.beta_fixed_prior_valid.astype(bool)
            & weekly.split.eq("train")
        )
        valid_beta_fixed_rows = weekly.loc[valid_beta_fixed_prior]
        valid_beta_dynamic = weekly.beta_dynamic_equation_valid.astype(bool)
        valid_beta_dynamic_rows = weekly.loc[valid_beta_dynamic]

        quality = {
            "model": "SEIRV-WN PINN",
            "training_code": "independent SEIRV-WN package",
            "prediction_path": "direct neural-network output",
            "ode_solver_used_for_prediction": False,
            "autodiff_physics": True,
            "complete_local_seirv_equations": True,
            "alpha_gamma_preserved_from_original": True,
            "latent_prior_generation_uses_migration": False,
            "formal_training_uses_lodes_migration": True,
            "migration_rate_is_regional_and_shared_by_compartments": True,
            "beta_formula_constraint": True,
            "beta_constraint_type": "fixed_E_equation_no_migration",
            "beta_fixed_prior_is_time_varying": True,
            "beta_fixed_prior_used_only_on_training_weeks": True,
            "beta_fixed_prior_generation_uses_migration": False,
            "beta_fixed_prior_valid_fraction_on_training_weeks": float(
                valid_beta_fixed_prior.loc[
                    weekly.split.eq("train")
                ].mean()
            ),
            "mean_abs_beta_network_fixed_prior_gap_training": (
                None
                if valid_beta_fixed_rows.empty
                else float(
                    valid_beta_fixed_rows.beta_fixed_prior_absolute_gap.mean()
                )
            ),
            "dynamic_beta_equation_is_diagnostic_only": True,
            "mean_abs_beta_network_dynamic_equation_gap": (
                None
                if valid_beta_dynamic_rows.empty
                else float(
                    valid_beta_dynamic_rows[
                        "beta_dynamic_equation_absolute_gap"
                    ].mean()
                )
            ),
            "validation_used": False,
            "test_labels_in_training_loss": False,
            "latent_priors_are_model_derived": bool(
                data_config.use_latent_priors
            ),
            "lodes_year": int(
                SEASON_TO_LODES_YEAR[data_config.season]
            ),
            "graph_is_symmetric": bool(
                np.allclose(graph, graph.T)
            ),
            "graph_mean_row_sum": float(
                graph.sum(axis=1).mean()
            ),
            "test_RMSE_fraction": float(
                macro["RMSE_fraction"]
            ),
            "mean_abs_test_migration_I_over_local_I_rhs": float(
                test_migration[
                    "abs_migration_I_over_abs_local_I_rhs"
                ].mean()
            ),
        }
        settings = {
            "run_timestamp": timestamp,
            "quick": bool(quick),
            "data": asdict(data_config),
            "model": asdict(model_config),
            "training": asdict(config),
            "fixed_weekly_parameters": FIXED_WEEKLY_PARAMETERS,
            "smoothed_i": str(Path(smoothed_i).resolve()),
            "features": str(Path(features).resolve()),
            "latent_priors": str(Path(latent_priors).resolve()),
            "fixed_beta_reference": str(
                Path(fixed_beta_reference).resolve()
            ),
            "tensorflow": tf.__version__,
            "gpu": [
                device.name
                for device in tf.config.list_physical_devices("GPU")
            ],
        }
        (seed_dir / "quality_checks.json").write_text(
            json.dumps(quality, indent=2), encoding="utf-8"
        )
        (seed_dir / "run_settings.json").write_text(
            json.dumps(settings, indent=2), encoding="utf-8"
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[2026]
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    result = run_experiment(
        seeds=tuple(args.seeds),
        output_dir=args.output_dir,
        quick=args.quick,
        run_name=args.run_name,
    )
    print(f"Finished SEIRV-WN: {result.resolve()}")


if __name__ == "__main__":
    main()
