"""Build the SEIRV weak-prior table with the shared causal generator.

SEIRV and SEIRV-WN intentionally use the same S/E/R weak priors so that the
model comparison changes only the migration term. The generator uses the full
local equations but deliberately excludes migration from prior construction.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from seirv_pinn.config import (  # noqa: E402
    FEATURE_PATH,
    LATENT_PRIOR_PATH,
    SMOOTHED_I_PATH,
)
from seirv_wn_pinn.scripts.build_complete_latent_priors import (  # noqa: E402
    build_complete_latent_priors as _build_complete_latent_priors,
)


ANCHOR_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "latent_compartment_anchor_weeks1_15.csv"
)


def build_complete_latent_priors(
    smoothed_i_path: str | Path = SMOOTHED_I_PATH,
    feature_path: str | Path = FEATURE_PATH,
    anchor_path: str | Path = ANCHOR_PATH,
    output_path: str | Path = LATENT_PRIOR_PATH,
):
    return _build_complete_latent_priors(
        smoothed_i_path=smoothed_i_path,
        feature_path=feature_path,
        anchor_path=anchor_path,
        output_path=output_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoothed-i", type=Path, default=SMOOTHED_I_PATH)
    parser.add_argument("--features", type=Path, default=FEATURE_PATH)
    parser.add_argument("--anchor", type=Path, default=ANCHOR_PATH)
    parser.add_argument("--output", type=Path, default=LATENT_PRIOR_PATH)
    args = parser.parse_args()
    result = build_complete_latent_priors(
        smoothed_i_path=args.smoothed_i,
        feature_path=args.features,
        anchor_path=args.anchor,
        output_path=args.output,
    )
    print(f"Saved {len(result)} rows to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
