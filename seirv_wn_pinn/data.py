"""Load included CSVs and build a no-validation train/test split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA, STATE_CODES, DataConfig


KEYS = ["season", "state_code", "season_week_index"]


@dataclass(frozen=True)
class ExperimentData:
    season: str
    state_codes: tuple[str, ...]
    weeks: np.ndarray
    time: np.ndarray
    i_obs: np.ndarray
    v_obs: np.ndarray
    s_prior: np.ndarray
    e_prior: np.ndarray
    r_prior: np.ndarray
    latent_prior_mask: np.ndarray
    beta_fixed_prior: np.ndarray
    beta_fixed_prior_mask: np.ndarray
    population: np.ndarray
    train_idx: np.ndarray
    test_idx: np.ndarray

    @property
    def n_states(self) -> int:
        return len(self.state_codes)

    @property
    def n_weeks(self) -> int:
        return len(self.weeks)

    @property
    def train_end_index(self) -> int:
        return int(self.train_idx[-1])

    def split_name(self, k: int) -> str:
        return "train" if int(k) <= self.train_end_index else "test"

    def vaccination_hazard(self, known_end: int) -> np.ndarray:
        """Causal S->V hazard; future values are held from the train boundary."""
        known_end = int(np.clip(known_end, 0, self.n_weeks - 1))
        output = np.zeros_like(self.v_obs, dtype=np.float32)
        for state in range(self.n_states):
            v = self.v_obs[:, state].astype(float)
            raw = np.zeros(self.n_weeks)
            for week in range(1, known_end + 1):
                raw[week] = max(v[week] - v[week - 1], 0.0) / max(
                    1.0 - v[week - 1], 0.05
                )
            smooth = (
                pd.Series(raw[: known_end + 1])
                .rolling(3, min_periods=1)
                .mean()
                .to_numpy()
            )
            output[: known_end + 1, state] = smooth
            output[known_end + 1 :, state] = float(
                np.mean(smooth[-min(3, len(smooth)) :])
            )
        return np.clip(output, 0.0, 0.30).astype(np.float32)

    def collocation_inputs(
        self, known_end: int, points_per_week: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Physics points cover the complete train+forecast domain."""
        count = (self.n_weeks - 1) * max(int(points_per_week), 1) + 1
        time = np.linspace(
            0.0, float(self.n_weeks - 1), count, dtype=np.float32
        ).reshape(-1, 1)
        weekly = self.vaccination_hazard(known_end)
        hazard = np.column_stack(
            [
                np.interp(time[:, 0], self.time[:, 0], weekly[:, state])
                for state in range(self.n_states)
            ]
        ).astype(np.float32)
        return time, hazard


def _pivot(frame: pd.DataFrame, column: str, weeks: np.ndarray) -> np.ndarray:
    table = frame.pivot(
        index="season_week_index", columns="state_code", values=column
    )
    table = table.reindex(index=weeks, columns=STATE_CODES)
    if table.isna().any().any():
        raise ValueError(f"Missing values in {column}.")
    return table.to_numpy(np.float32)


def load_experiment_data(
    smoothed_i_path: str | Path,
    feature_path: str | Path,
    latent_prior_path: str | Path | None = None,
    config: DataConfig = DATA,
    fixed_beta_reference_path: str | Path | None = None,
    require_fixed_beta_reference: bool = False,
) -> ExperimentData:
    config.validate()
    smooth = pd.read_csv(smoothed_i_path)
    features = pd.read_csv(feature_path)

    need_smooth = set(KEYS + ["I_PINN_smoothed_fraction"])
    need_features = set(KEYS + ["population_weekly", "vax_state_pct_weekly"])
    if missing := need_smooth - set(smooth.columns):
        raise ValueError(f"Smoothed I is missing: {sorted(missing)}")
    if missing := need_features - set(features.columns):
        raise ValueError(f"Feature data is missing: {sorted(missing)}")
    if smooth.duplicated(KEYS).any() or features.duplicated(KEYS).any():
        raise ValueError("Duplicate season-state-week keys.")

    merged = features.merge(
        smooth[KEYS + ["I_PINN_smoothed_fraction"]],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )
    weeks = np.arange(config.start_week, config.end_week + 1, dtype=np.int32)
    part = merged[
        merged.season.astype(str).eq(config.season)
        & merged.state_code.isin(STATE_CODES)
        & merged.season_week_index.isin(weeks)
    ].copy()
    expected = len(weeks) * len(STATE_CODES)
    if len(part) != expected:
        raise ValueError(f"Expected {expected} rows, found {len(part)}.")

    i_obs = _pivot(part, "I_PINN_smoothed_fraction", weeks)
    v_obs = _pivot(part, "vax_state_pct_weekly", weeks) / 100.0
    population = _pivot(part, "population_weekly", weeks)
    if (
        np.any((i_obs < 0) | (i_obs > 1))
        or np.any((v_obs < 0) | (v_obs > 1))
        or np.any(population <= 0)
    ):
        raise ValueError("Invalid I, V, or population values.")

    shape = (len(weeks), len(STATE_CODES))
    s_prior = np.zeros(shape, dtype=np.float32)
    e_prior = np.zeros(shape, dtype=np.float32)
    r_prior = np.zeros(shape, dtype=np.float32)
    prior_mask = np.zeros(shape, dtype=bool)
    beta_fixed_prior = np.zeros(shape, dtype=np.float32)
    beta_fixed_prior_mask = np.zeros(shape, dtype=bool)
    if config.use_latent_priors:
        if latent_prior_path is None:
            raise ValueError("use_latent_priors=True requires latent_prior_path.")
        prior = pd.read_csv(latent_prior_path).rename(
            columns={"season_week": "season_week_index"}
        )
        prior_columns = [
            "S_prior_fraction",
            "E_prior_fraction",
            "R_prior_fraction",
        ]
        if missing := set(KEYS + prior_columns) - set(prior.columns):
            raise ValueError(f"Latent prior is missing: {sorted(missing)}")
        if prior.duplicated(KEYS).any():
            raise ValueError("Duplicate keys in latent prior.")
        selected = prior[
            prior.season.astype(str).eq(config.season)
            & prior.state_code.isin(STATE_CODES)
            & prior.season_week_index.isin(weeks)
        ].copy()
        if len(selected) != expected:
            raise ValueError(
                f"Expected {expected} latent-prior rows, found {len(selected)}."
            )
        s_prior = _pivot(selected, "S_prior_fraction", weeks)
        e_prior = _pivot(selected, "E_prior_fraction", weeks)
        r_prior = _pivot(selected, "R_prior_fraction", weeks)
        prior_mask[:] = True
        latent_values = np.stack([s_prior, e_prior, r_prior], axis=-1)
        if not np.isfinite(latent_values).all() or np.any(
            latent_values < 0.0
        ):
            raise ValueError("S, E, and R priors must be finite and nonnegative.")

    if fixed_beta_reference_path is not None:
        reference = pd.read_csv(fixed_beta_reference_path).rename(
            columns={"season_week": "season_week_index"}
        )
        reference_columns = [
            "beta_fixed_prior_per_week",
            "beta_fixed_prior_valid",
        ]
        if missing := set(KEYS + reference_columns) - set(reference.columns):
            raise ValueError(
                f"Fixed beta reference is missing: {sorted(missing)}"
            )
        if reference.duplicated(KEYS).any():
            raise ValueError("Duplicate keys in fixed beta reference.")
        selected_reference = reference[
            reference.season.astype(str).eq(config.season)
            & reference.state_code.isin(STATE_CODES)
            & reference.season_week_index.isin(weeks)
        ].copy()
        if len(selected_reference) != expected:
            raise ValueError(
                f"Expected {expected} fixed-beta rows, found "
                f"{len(selected_reference)}."
            )
        beta_fixed_prior_mask = (
            _pivot(selected_reference, "beta_fixed_prior_valid", weeks) > 0.5
        )
        beta_table = selected_reference.pivot(
            index="season_week_index",
            columns="state_code",
            values="beta_fixed_prior_per_week",
        ).reindex(index=weeks, columns=STATE_CODES)
        beta_values = beta_table.to_numpy(float)
        if not np.isfinite(beta_values[beta_fixed_prior_mask]).all() or np.any(
            beta_values[beta_fixed_prior_mask] < 0.0
        ):
            raise ValueError(
                "Valid fixed beta references must be finite and nonnegative."
            )
        beta_fixed_prior = np.where(
            beta_fixed_prior_mask, beta_values, 0.0
        ).astype(np.float32)
    elif require_fixed_beta_reference:
        raise ValueError(
            "SEIRV-WN training requires a separate fixed beta reference CSV."
        )

    train_idx = np.flatnonzero(weeks <= config.train_end_week).astype(np.int32)
    test_idx = np.flatnonzero(weeks > config.train_end_week).astype(np.int32)
    if len(train_idx) < 3 or len(test_idx) < 1:
        raise ValueError("Need at least three training weeks and one test week.")

    time = np.arange(len(weeks), dtype=np.float32).reshape(-1, 1)
    return ExperimentData(
        config.season,
        STATE_CODES,
        weeks,
        time,
        i_obs,
        v_obs,
        s_prior,
        e_prior,
        r_prior,
        prior_mask,
        beta_fixed_prior,
        beta_fixed_prior_mask,
        population,
        train_idx,
        test_idx,
    )
