"""Season-specific symmetric WN graph from LEHD LODES commuting flows."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ROOT, SEASON_TO_LODES_YEAR, STATE_CODES


def weight_matrix(
    order: tuple[str, ...] = STATE_CODES,
    season: str = "2022-23",
    population: np.ndarray | None = None,
) -> np.ndarray:
    """Return a per-capita, symmetric, mean-row-sum-normalized graph.

    Raw CSV rows are residence/origin states and columns are workplace/
    destination states. Directed commuter shares are first normalized by the
    origin population, then averaged with the reverse direction because the
    current WN diffusion operator requires a symmetric graph.
    """
    if season not in SEASON_TO_LODES_YEAR:
        raise ValueError(f"No commuting matrix configured for {season!r}.")
    if population is None:
        raise ValueError("population is required for per-capita graph weights.")

    year = SEASON_TO_LODES_YEAR[season]
    path = ROOT / "data" / "processed" / f"commuting_flows_{year}.csv"
    frame = pd.read_csv(path, index_col="origin")
    frame.index = frame.index.astype(str).str.strip()
    frame.columns = frame.columns.astype(str).str.strip()

    missing = (set(order) - set(frame.index)) | (set(order) - set(frame.columns))
    if missing:
        raise ValueError(f"Commuting matrix is missing states: {sorted(missing)}")
    flows = frame.loc[list(order), list(order)].to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(flows)) or np.any(flows < 0):
        raise ValueError("Invalid commuting-flow values.")
    np.fill_diagonal(flows, 0.0)

    population = np.asarray(population, dtype=np.float64)
    if population.shape != (len(order),) or np.any(population <= 0):
        raise ValueError("Invalid population vector for WN graph.")

    directed_rate = flows / population[:, None]
    weights = 0.5 * (directed_rate + directed_rate.T)
    np.fill_diagonal(weights, 0.0)
    if not np.allclose(weights, weights.T, atol=1.0e-12):
        raise ValueError("WN graph must be symmetric.")

    mean_row_sum = float(weights.sum(axis=1).mean())
    if mean_row_sum <= 0:
        raise ValueError("Commuting graph has no positive edges.")
    normalized = weights / mean_row_sum
    if not np.isclose(normalized.sum(axis=1).mean(), 1.0, atol=1.0e-6):
        raise RuntimeError("WN graph normalization failed.")
    return normalized.astype(np.float32)
