"""Build the fixed no-migration beta reference used only by SEIRV-WN.

The S, E and I series are read from the already generated compartment table
and are never changed here. With one week as the time unit, beta is
reconstructed directly from the original local E equation:

    q_E = dE/dt + (alpha_E + mu_E) E,
    beta_ref = q_E / (S I).

No migration term is included.  The resulting curve is computed once before
training and is supplied only as a soft reference for the SEIRV-WN beta
network; it is not an ODE/SEIRV input and is not recomputed during training.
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
    FIXED_BETA_REFERENCE_PATH,
    LATENT_PRIOR_PATH,
    MODEL,
    MU_E,
    STATE_CODES,
)


KEYS = ["season", "state_code", "season_week_index"]


def _causal_difference(values: np.ndarray) -> np.ndarray:
    difference = np.zeros_like(values, dtype=float)
    difference[1:] = values[1:] - values[:-1]
    return difference


def build_fixed_beta_reference(
    latent_prior_path: str | Path = LATENT_PRIOR_PATH,
    output_path: str | Path = FIXED_BETA_REFERENCE_PATH,
) -> pd.DataFrame:
    prior = pd.read_csv(latent_prior_path).rename(
        columns={"season_week": "season_week_index"}
    )
    required = set(
        KEYS
        + [
            "S_prior_fraction",
            "E_prior_fraction",
            "I_observed_smoothed_fraction",
        ]
    )
    if missing := required - set(prior.columns):
        raise ValueError(f"Latent compartment data is missing: {sorted(missing)}")
    if prior.duplicated(KEYS).any():
        raise ValueError("Duplicate season-state-week keys in compartment data.")

    frames: list[pd.DataFrame] = []
    for (season, state_code), group in prior.groupby(
        ["season", "state_code"], sort=True
    ):
        group = group.sort_values("season_week_index").copy()
        s = group["S_prior_fraction"].to_numpy(float)
        e = group["E_prior_fraction"].to_numpy(float)
        i = group["I_observed_smoothed_fraction"].to_numpy(float)
        de = _causal_difference(e)

        incidence_from_e = de + (ALPHA + MU_E) * e
        denominator = s * i
        stable_denominator = denominator + MODEL.beta_formula_denominator_floor

        beta_raw = incidence_from_e / stable_denominator
        valid = (
            np.isfinite(beta_raw)
            & (denominator > MODEL.beta_formula_denominator_floor)
            & (incidence_from_e > 0.0)
            & (beta_raw >= MODEL.beta_min)
            & (beta_raw <= MODEL.beta_max)
        )
        beta_fixed = np.where(valid, beta_raw, np.nan)

        output = group[KEYS].copy()
        output["beta_fixed_prior_per_week"] = beta_fixed
        output["beta_fixed_prior_valid"] = valid
        output["beta_reference_raw_per_week"] = beta_raw
        output["beta_reference_out_of_range"] = np.isfinite(beta_raw) & (
            (beta_raw < MODEL.beta_min) | (beta_raw > MODEL.beta_max)
        )
        output["beta_reference_denominator_SI"] = denominator
        output["incidence_from_E_fraction_per_week"] = incidence_from_e
        output["beta_reference_method"] = (
            "fixed_E_equation_no_migration_causal_difference"
        )
        output["migration_used_in_reference"] = False
        frames.append(output)

    result = (
        pd.concat(frames, ignore_index=True)
        .sort_values(KEYS)
        .reset_index(drop=True)
    )
    expected = 3 * len(STATE_CODES) * 52
    if len(result) != expected or result.duplicated(KEYS).any():
        raise RuntimeError("Fixed beta reference failed its key/row-count check.")
    valid_values = result.loc[
        result["beta_fixed_prior_valid"], "beta_fixed_prior_per_week"
    ]
    if not np.isfinite(valid_values).all():
        raise RuntimeError("Valid fixed beta references must be finite.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-priors", type=Path, default=LATENT_PRIOR_PATH)
    parser.add_argument("--output", type=Path, default=FIXED_BETA_REFERENCE_PATH)
    args = parser.parse_args()
    result = build_fixed_beta_reference(args.latent_priors, args.output)
    print(f"Saved {len(result)} rows to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
