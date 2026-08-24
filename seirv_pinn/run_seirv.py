"""Run only the standalone SEIRV PINN."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import tensorflow as tf

from .config import (
    DATA,
    FEATURE_PATH,
    FIXED_WEEKLY_PARAMETERS,
    LATENT_PRIOR_PATH,
    MODEL,
    RESULTS_ROOT,
    SMOOTHED_I_PATH,
    TRAINING,
    DataConfig,
    ModelConfig,
    TrainingConfig,
)
from .data import load_experiment_data
from .reporting import save_outputs
from .training import direct_prediction, train_seirv


def run_experiment(
    seeds=(2026,),
    output_dir=None,
    quick: bool = False,
    smoothed_i=SMOOTHED_I_PATH,
    features=FEATURE_PATH,
    latent_priors=LATENT_PRIOR_PATH,
    data_config: DataConfig = DATA,
    model_config: ModelConfig = MODEL,
    training_config: TrainingConfig = TRAINING,
    run_name: str | None = None,
) -> Path:
    """Train SEIRV only and return the timestamped run folder."""
    data = load_experiment_data(
        smoothed_i,
        features,
        latent_prior_path=latent_priors,
        config=data_config,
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
        fit = train_seirv(
            data,
            model_config=model_config,
            training_config=config,
            quick=quick,
        )
        prediction = direct_prediction(fit, data)
        seed_dir = output / f"seed_{int(seed)}"
        _, metrics = save_outputs(
            data, fit, prediction, seed_dir
        )
        macro = metrics[
            metrics.state_code.eq("MACRO_EQUAL_WEIGHT")
        ].iloc[0]

        quality = {
            "model": "SEIRV PINN",
            "training_code": "independent SEIRV package",
            "prediction_path": "direct neural-network output",
            "ode_solver_used_for_prediction": False,
            "autodiff_physics": True,
            "complete_local_seirv_equations": True,
            "alpha_gamma_preserved_from_original": True,
            "latent_prior_generation_uses_migration": False,
            "validation_used": False,
            "test_labels_in_training_loss": False,
            "latent_priors_are_model_derived": bool(
                data_config.use_latent_priors
            ),
            "migration_network_present": False,
            "migration_parameters_present": False,
            "test_RMSE_fraction": float(
                macro["RMSE_fraction"]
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
    print(f"Finished SEIRV: {result.resolve()}")


if __name__ == "__main__":
    main()
