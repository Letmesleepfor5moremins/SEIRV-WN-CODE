"""Run only the added ODE-SEIR and ODE-SIR baselines."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .config import (
    DATA, FEATURE_PATH, LATENT_PRIOR_PATH, ODE, RESULTS_ROOT,
    SMOOTHED_I_PATH, DataConfig, ODEConfig,
)
from .data import load_ode_data
from .ode_from_code20260818_1 import fit_ode_baselines
from .reporting_from_ode18 import save_outputs


def run_experiment(
    seeds=(2026,), output_dir=None, quick=False,
    smoothed_i=SMOOTHED_I_PATH, features=FEATURE_PATH,
    latent_priors=LATENT_PRIOR_PATH,
    data_config: DataConfig = DATA, ode_config: ODEConfig = ODE,
    run_name: str | None = None,
) -> Path:
    data = load_ode_data(
        latent_priors, data_config, smoothed_i=smoothed_i, features=features
    )
    ode_config.validate()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    label = run_name or "ode_seir_sir"
    root = Path(output_dir) if output_dir else RESULTS_ROOT
    output = root / f"{timestamp}_{label}"
    output.mkdir(parents=True, exist_ok=False)
    for seed in seeds:
        results = fit_ode_baselines(
            data, run_ode_sir=True, run_ode_seir=True,
            config=ode_config, quick=quick, seed=int(seed),
        )
        seed_dir = output / f"seed_{int(seed)}"
        _, metrics = save_outputs(data, results, seed_dir)
        settings = {
            "run_timestamp": timestamp, "data": asdict(data_config),
            "quick": bool(quick), "ode": asdict(ode_config),
            "ode_source": "code20260818-1/ode_baselines.py",
            "smoothed_i": str(Path(smoothed_i).resolve()),
            "features": str(Path(features).resolve()),
            "latent_priors": str(Path(latent_priors).resolve()),
        }
        quality = {
            "models": ["ODE-SEIR", "ODE-SIR"],
            "validation_used": False, "test_labels_in_parameter_fit": False,
            "prediction_path": "code20260818-1 LSODA integration",
            "ode_source": "code20260818-1/ode_baselines.py",
            "all_optimizers_succeeded": bool(
                all(result.diagnostics.success.all() for result in results)
            ),
            "test_macro_RMSE_fraction": {
                model: float(metrics[
                    metrics.model.eq(model)
                    & metrics.state_code.eq("MACRO_EQUAL_WEIGHT")
                ].iloc[0]["RMSE_fraction"])
                for model in ("ODE-SEIR", "ODE-SIR")
            },
        }
        (seed_dir / "run_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        (seed_dir / "quality_checks.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    return output
