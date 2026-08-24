"""Aggregate LEHD LODES interstate commuters into season-ready matrices.

Each raw auxiliary OD file is keyed by workplace state. Rows contain a home
Census block, a work Census block, and S000 primary-job counts. The output CSV
uses residence/origin states as rows and workplace/destination states as
columns. Diagonal entries are zero because only interstate commuting is used by
the WN graph.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "lodes_raw"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed"

STATE_CODES = ("DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV")
STATE_FIPS = {
    "DE": "10",
    "DC": "11",
    "FL": "12",
    "GA": "13",
    "MD": "24",
    "NC": "37",
    "SC": "45",
    "VA": "51",
    "WV": "54",
}
FIPS_TO_STATE = {value: key for key, value in STATE_FIPS.items()}


def build_year(year: int, raw_root: Path = RAW_ROOT) -> pd.DataFrame:
    """Return directed primary-job commuters for one LODES data year."""
    matrix = pd.DataFrame(
        0,
        index=pd.Index(STATE_CODES, name="origin"),
        columns=STATE_CODES,
        dtype=np.int64,
    )

    for destination in STATE_CODES:
        path = (
            raw_root
            / str(int(year))
            / f"{destination.lower()}_od_aux_JT01_{int(year)}.csv.gz"
        )
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing LODES file: {path}")

        frame = pd.read_csv(
            path,
            usecols=["h_geocode", "S000"],
            dtype={"h_geocode": str},
        )
        if np.any(frame["S000"].to_numpy(float) < 0):
            raise ValueError(f"Negative commuter count in {path.name}")

        home_fips = frame["h_geocode"].str.zfill(15).str[:2]
        totals = frame.assign(home_fips=home_fips).groupby("home_fips")["S000"].sum()
        for fips, value in totals.items():
            origin = FIPS_TO_STATE.get(str(fips))
            if origin is not None and origin != destination:
                matrix.loc[origin, destination] = int(value)

    if matrix.shape != (len(STATE_CODES), len(STATE_CODES)):
        raise RuntimeError("Unexpected commuting matrix shape.")
    if not np.all(np.diag(matrix.to_numpy()) == 0):
        raise RuntimeError("Commuting matrix diagonal must be zero.")
    if int(matrix.to_numpy().sum()) <= 0:
        raise RuntimeError("Commuting matrix contains no interstate flows.")
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", type=int, default=[2021, 2022, 2023])
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    for year in args.years:
        matrix = build_year(year, args.raw_root)
        output = args.output_root / f"commuting_flows_{year}.csv"
        matrix.to_csv(output)
        print(
            f"Saved {output} with "
            f"{int(matrix.to_numpy().sum()):,} selected interstate commuters."
        )


if __name__ == "__main__":
    main()
