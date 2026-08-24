"""Configuration for the added classical ODE baselines."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
RESULTS_ROOT = ROOT / "results"
LATENT_PRIOR_PATH = (
    PROJECT_ROOT / "seirv_wn_pinn" / "data" / "processed"
    / "latent_compartment_priors_3_seasons_complete.csv"
)
SMOOTHED_I_PATH = (
    PROJECT_ROOT / "seirv_wn_pinn" / "data" / "processed"
    / "PINN_I_smoothed_3_seasons_complete.csv"
)
FEATURE_PATH = (
    PROJECT_ROOT / "seirv_wn_pinn" / "data" / "processed"
    / "model_input_weekly.csv"
)
STATE_CODES = ("DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV")
COMPARTMENTS = ("S", "E", "I", "R", "V")
ALPHA = 0.238 * 7.0
GAMMA = 0.100 * 7.0


@dataclass(frozen=True)
class DataConfig:
    season: str = "2022-23"
    start_week: int = 1
    train_end_week: int = 17
    end_week: int = 21
    use_latent_priors: bool = True

    def validate(self) -> None:
        if not (1 <= self.start_week <= self.train_end_week < self.end_week <= 52):
            raise ValueError("Expected start_week <= train_end_week < end_week <= 52.")


@dataclass(frozen=True)
class ODEConfig:
    """Exact ODE configuration from code20260818-1."""

    beta_min: float = 0.05
    beta_max: float = 4.00
    beta_basis_count: int = 3
    beta_coefficient_limit: float = 2.0
    beta_regularization: float = 1.0e-3
    initial_state_regularization: float = 5.0e-2
    starts: int = 3
    max_nfev: int = 1000
    quick_starts: int = 1
    quick_max_nfev: int = 120

    def validate(self) -> None:
        if not (0.0 < self.beta_min < self.beta_max):
            raise ValueError("Expected 0 < beta_min < beta_max.")
        if self.beta_basis_count < 1 or self.beta_coefficient_limit <= 0:
            raise ValueError("Invalid ODE beta basis settings.")
        if min(self.starts, self.max_nfev, self.quick_starts, self.quick_max_nfev) < 1:
            raise ValueError("Invalid ODE optimizer settings.")


DATA = DataConfig()
ODE = ODEConfig()
