"""Load exactly the same I proxy and population used by the PINNs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from seirv_wn_pinn.data import load_experiment_data

from .config import (
    DATA, FEATURE_PATH, LATENT_PRIOR_PATH, SMOOTHED_I_PATH,
    STATE_CODES, DataConfig,
)


KEYS = ["season", "state_code", "season_week_index"]


@dataclass(frozen=True)
class ODEData:
    season: str
    state_codes: tuple[str, ...]
    weeks: np.ndarray
    time: np.ndarray
    i_obs: np.ndarray
    v_obs: np.ndarray
    s_prior: np.ndarray
    e_prior: np.ndarray
    r_prior: np.ndarray
    population: np.ndarray
    train_idx: np.ndarray
    validation_idx: np.ndarray
    test_idx: np.ndarray

    @property
    def n_states(self) -> int:
        return len(self.state_codes)

    @property
    def n_weeks(self) -> int:
        return len(self.weeks)

    def split_name(self, index: int) -> str:
        return "train" if int(index) <= int(self.train_idx[-1]) else "test"

    def seir_initial(self, state: int) -> np.ndarray:
        # Classical SEIR has no V compartment, so initial V is folded into R.
        value = np.array(
            [self.s_prior[0, state], self.e_prior[0, state], self.i_obs[0, state],
             self.r_prior[0, state] + self.v_obs[0, state]], dtype=np.float64
        )
        return value / value.sum()

    def sir_initial(self, state: int) -> np.ndarray:
        # Classical SIR has no E or V: E is folded into S and V into R.
        value = np.array(
            [self.s_prior[0, state] + self.e_prior[0, state], self.i_obs[0, state],
             self.r_prior[0, state] + self.v_obs[0, state]], dtype=np.float64
        )
        return value / value.sum()


def load_ode_data(
    latent_priors: str | Path = LATENT_PRIOR_PATH,
    config: DataConfig = DATA,
    smoothed_i: str | Path = SMOOTHED_I_PATH,
    features: str | Path = FEATURE_PATH,
) -> ODEData:
    """Use the original PINN loader so I and population are byte-for-byte aligned."""
    base = load_experiment_data(
        smoothed_i, features, latent_prior_path=latent_priors, config=config
    )
    return ODEData(
        season=base.season,
        state_codes=base.state_codes,
        weeks=base.weeks,
        time=base.time,
        i_obs=base.i_obs,
        v_obs=base.v_obs,
        s_prior=base.s_prior,
        e_prior=base.e_prior,
        r_prior=base.r_prior,
        population=base.population,
        train_idx=base.train_idx,
        validation_idx=np.empty(0, dtype=np.int32),
        test_idx=base.test_idx,
    )
