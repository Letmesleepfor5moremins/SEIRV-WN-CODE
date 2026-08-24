"""Build SEIRV-WN weak priors after effective-vaccination preprocessing.

Only the SEIRV-WN data are changed. The established bounded S/E/I/R/V prior is
used as the source. E, I and R remain unchanged. Effective V starts from zero;
the removed V mass is returned to S so every row remains nonnegative and sums
to one. Migration is not used to generate these weak priors.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from config import (  # noqa: E402
    ALPHA,
    FEATURE_PATH,
    GAMMA,
    LAMBDA,
    LATENT_PRIOR_PATH,
    MU_E,
    MU_I,
    MU_R,
    MU_S,
    SMOOTHED_I_PATH,
    STATE_CODES,
)


KEYS = ["season", "state_code", "season_week_index"]
BASE_PRIOR_PATH = (
    PACKAGE_ROOT
    / "data"
    / "processed"
    / "latent_compartment_priors_3_seasons_complete.csv"
)


def _causal_difference(values: np.ndarray) -> np.ndarray:
    result = np.zeros_like(values, dtype=float)
    result[1:] = values[1:] - values[:-1]
    return result


def _vaccination_hazard(v: np.ndarray) -> np.ndarray:
    raw = np.zeros_like(v, dtype=float)
    for week in range(1, len(v)):
        raw[week] = max(v[week] - v[week - 1], 0.0) / max(
            1.0 - v[week - 1], 0.05
        )
    return (
        pd.Series(raw)
        .rolling(3, min_periods=1)
        .mean()
        .clip(0.0, 0.30)
        .to_numpy(float)
    )


def build_complete_latent_priors(
    smoothed_i_path: str | Path = SMOOTHED_I_PATH,
    feature_path: str | Path = FEATURE_PATH,
    anchor_path: str | Path | None = None,
    output_path: str | Path = LATENT_PRIOR_PATH,
    base_prior_path: str | Path = BASE_PRIOR_PATH,
) -> pd.DataFrame:
    del anchor_path  # Kept only for compatibility with the existing wrapper.
    base = pd.read_csv(base_prior_path).rename(
        columns={"season_week": "season_week_index"}
    )
    features = pd.read_csv(feature_path)
    smooth = pd.read_csv(smoothed_i_path)

    base_columns = KEYS + [
        "population_persons",
        "S_prior_fraction",
        "E_prior_fraction",
        "I_observed_smoothed_fraction",
        "R_prior_fraction",
        "V_observed_fraction",
    ]
    feature_columns = KEYS + [
        "vax_state_pct_weekly",
        "vax_state_pct_weekly_original_cumulative",
        "vaccination_baseline_removed_pct",
        "vaccine_effectiveness_fixed",
        "vaccine_effectiveness_source",
    ]
    smooth_columns = KEYS + ["I_PINN_smoothed_fraction"]
    for name, frame, columns in (
        ("base prior", base, base_columns),
        ("features", features, feature_columns),
        ("smoothed I", smooth, smooth_columns),
    ):
        if missing := set(columns) - set(frame.columns):
            raise ValueError(f"{name} is missing: {sorted(missing)}")
        if frame.duplicated(KEYS).any():
            raise ValueError(f"Duplicate keys in {name}.")

    merged = base[base_columns].merge(
        features[feature_columns], on=KEYS, how="inner", validate="one_to_one"
    ).merge(
        smooth[smooth_columns], on=KEYS, how="inner", validate="one_to_one"
    )
    merged = merged.loc[merged["state_code"].isin(STATE_CODES)].copy()
    expected = 3 * len(STATE_CODES) * 52
    if len(merged) != expected:
        raise ValueError(f"Expected {expected} rows, found {len(merged)}.")

    frames: list[pd.DataFrame] = []
    for (_, _), group in merged.groupby(["season", "state_code"], sort=True):
        group = group.sort_values("season_week_index").copy()
        population = group["population_persons"].to_numpy(float)
        s_original = group["S_prior_fraction"].to_numpy(float)
        e = group["E_prior_fraction"].to_numpy(float)
        i = group["I_PINN_smoothed_fraction"].to_numpy(float)
        r = group["R_prior_fraction"].to_numpy(float)
        v_original = group["V_observed_fraction"].to_numpy(float)
        v = group["vax_state_pct_weekly"].to_numpy(float) / 100.0

        # Return baseline and non-effective cumulative coverage to S. This is
        # a data transformation only; no model equation or parameter changes.
        s = s_original + v_original - v
        causal_di = _causal_difference(i)
        causal_de = _causal_difference(e)
        q = causal_de + (ALPHA + MU_E) * e
        hazard = _vaccination_hazard(v)
        s_rhs = LAMBDA - q - MU_S * s - hazard * s
        r_rhs = GAMMA * i - MU_R * r

        output = group[KEYS].copy()
        output["population_persons"] = population
        output["S_prior_fraction"] = s
        output["E_prior_fraction"] = e
        output["I_observed_smoothed_fraction"] = i
        output["R_prior_fraction"] = r
        output["V_observed_fraction"] = v
        output["V_original_cumulative_fraction"] = v_original
        output["V_baseline_removed_fraction"] = (
            group["vaccination_baseline_removed_pct"].to_numpy(float) / 100.0
        )
        output["vaccine_effectiveness_fixed"] = group[
            "vaccine_effectiveness_fixed"
        ].to_numpy(float)
        output["vaccine_effectiveness_source"] = group[
            "vaccine_effectiveness_source"
        ].to_numpy()
        for name, fraction in (("S", s), ("E", e), ("I", i), ("R", r), ("V", v)):
            output[f"{name}_persons"] = fraction * population
        output["causal_delta_I_fraction_per_week"] = causal_di
        output["causal_delta_E_fraction_per_week"] = causal_de
        output["E_ode_unclipped_fraction"] = e
        output["new_exposure_q_unclipped_fraction_per_week"] = q
        output["new_exposure_q_fraction_per_week"] = np.maximum(q, 0.0)
        output["vaccination_hazard_per_week"] = hazard
        output["S_rhs_fraction_per_week"] = s_rhs
        output["R_rhs_fraction_per_week"] = r_rhs
        output["compartment_sum_fraction"] = s + e + i + r + v
        output["prior_method"] = (
            "bounded_original_prior_with_zero_based_effective_vaccination"
        )
        output["migration_used_in_generation"] = False
        output["prior_is_observed"] = False
        output["I_and_V_are_observation_informed"] = True
        output["S_E_R_are_model_derived_weak_priors"] = True
        output["vaccination_started_at_zero"] = True
        frames.append(output)

    result = pd.concat(frames, ignore_index=True).sort_values(KEYS)
    fractions = result[
        [
            "S_prior_fraction",
            "E_prior_fraction",
            "I_observed_smoothed_fraction",
            "R_prior_fraction",
            "V_observed_fraction",
        ]
    ].to_numpy(float)
    if not np.isfinite(fractions).all() or np.any(fractions < 0.0):
        raise RuntimeError("Generated compartment priors are invalid.")
    if not np.allclose(result["compartment_sum_fraction"], 1.0, atol=1.0e-8):
        raise RuntimeError("Generated compartment priors do not conserve mass.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoothed-i", type=Path, default=SMOOTHED_I_PATH)
    parser.add_argument("--features", type=Path, default=FEATURE_PATH)
    parser.add_argument("--output", type=Path, default=LATENT_PRIOR_PATH)
    parser.add_argument("--base-prior", type=Path, default=BASE_PRIOR_PATH)
    args = parser.parse_args()
    result = build_complete_latent_priors(
        smoothed_i_path=args.smoothed_i,
        feature_path=args.features,
        output_path=args.output,
        base_prior_path=args.base_prior,
    )
    print(f"Saved {len(result)} rows to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
