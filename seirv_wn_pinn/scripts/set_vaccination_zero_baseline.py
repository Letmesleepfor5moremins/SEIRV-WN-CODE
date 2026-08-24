"""Build the SEIRV-WN effective-vaccination series.

For each season-state series, cumulative coverage is reset to zero at week 1
and its subsequent increment is multiplied by a fixed season-specific vaccine
effectiveness (VE). The original cumulative coverage columns are retained.
Running this script again is safe because it always starts from the originals.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["season", "state_code", "season_week_index"]
ORIGINAL_VAX = "vax_state_pct_weekly_original_cumulative"
ORIGINAL_STATE_COUNT = "vaccinated_state_count_original_cumulative"
ORIGINAL_PRIMARY_COUNT = "vaccinated_primary_count_original_cumulative"

# Fixed seasonal influenza vaccine effectiveness. These are preprocessing
# constants, not trainable model parameters.
VACCINE_EFFECTIVENESS_BY_SEASON = {
    "2021-22": 0.36,
    "2022-23": 0.44,
    "2023-24": 0.47,
}
VACCINE_EFFECTIVENESS_SOURCE_BY_SEASON = {
    "2021-22": "CDC_US_Flu_VE_2021_22",
    "2022-23": "CDC_VISION_Flu_VE_2022_23",
    "2023-24": "CDC_VISION_Flu_VE_2023_24",
}


def set_vaccination_zero_baseline(
    input_path: str | Path, output_path: str | Path
) -> pd.DataFrame:
    frame = pd.read_csv(input_path)
    required = set(KEYS + ["population_weekly", "vax_state_pct_weekly"])
    if missing := required - set(frame.columns):
        raise ValueError(f"Model input is missing: {sorted(missing)}")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate season-state-week keys in model input.")

    if ORIGINAL_VAX not in frame.columns:
        frame[ORIGINAL_VAX] = frame["vax_state_pct_weekly"]
    original_vax = frame[ORIGINAL_VAX].astype(float)
    baseline = original_vax.groupby(
        [frame["season"], frame["state_code"]]
    ).transform("first")
    season = frame["season"].astype(str)
    vaccine_effectiveness = season.map(VACCINE_EFFECTIVENESS_BY_SEASON)
    if vaccine_effectiveness.isna().any():
        unknown = sorted(season.loc[vaccine_effectiveness.isna()].unique())
        raise ValueError(f"No fixed vaccine effectiveness for: {unknown}")
    relative_vax = (
        np.maximum(original_vax - baseline, 0.0)
        * vaccine_effectiveness.to_numpy(float)
    )

    if (
        "vaccinated_state_count" in frame.columns
        and ORIGINAL_STATE_COUNT not in frame.columns
    ):
        frame[ORIGINAL_STATE_COUNT] = frame["vaccinated_state_count"]
    if (
        "vaccinated_primary_count" in frame.columns
        and ORIGINAL_PRIMARY_COUNT not in frame.columns
    ):
        frame[ORIGINAL_PRIMARY_COUNT] = frame["vaccinated_primary_count"]

    frame["vaccination_baseline_removed_pct"] = baseline
    frame["vaccine_effectiveness_fixed"] = vaccine_effectiveness
    frame["vaccine_effectiveness_source"] = season.map(
        VACCINE_EFFECTIVENESS_SOURCE_BY_SEASON
    )
    frame["vaccination_series_definition"] = (
        "VE_times_cumulative_coverage_increment_from_season_week_1"
    )
    frame["vax_state_pct_weekly"] = relative_vax
    relative_count = relative_vax / 100.0 * frame["population_weekly"]
    if "vaccinated_state_count" in frame.columns:
        frame["vaccinated_state_count"] = relative_count
    if "vaccinated_primary_count" in frame.columns:
        frame["vaccinated_primary_count"] = relative_count
    frame["vaccination_started_at_zero"] = True

    first = frame.sort_values(KEYS).groupby(
        ["season", "state_code"], sort=False
    ).head(1)
    if not np.allclose(first["vax_state_pct_weekly"], 0.0):
        raise RuntimeError("Vaccination baseline conversion failed.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.input
    result = set_vaccination_zero_baseline(args.input, output)
    print(f"Saved {len(result)} rows to {Path(output).resolve()}")


if __name__ == "__main__":
    main()
