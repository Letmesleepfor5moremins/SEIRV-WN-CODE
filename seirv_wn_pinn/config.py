"""Configuration for the standalone SEIRV-WN direct-output PINN."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "results"
SMOOTHED_I_PATH = ROOT / "data" / "processed" / "PINN_I_smoothed_3_seasons_complete.csv"
FEATURE_PATH = ROOT / "data" / "processed" / "model_input_weekly.csv"
LATENT_PRIOR_PATH = (
    ROOT
    / "data"
    / "processed"
    / "latent_compartment_priors_effective_vaccination_no_migration.csv"
)
FIXED_BETA_REFERENCE_PATH = (
    ROOT
    / "data"
    / "processed"
    / "beta_reference_from_SE_data_no_migration.csv"
)

STATE_CODES = ("DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV")
COMPARTMENTS = ("S", "E", "I", "R", "V")
SEASON_TO_LODES_YEAR = {"2021-22": 2021, "2022-23": 2022, "2023-24": 2023}

# Week is the time unit.  ALPHA and GAMMA are preserved exactly from the
# original project.  The demographic rates below are fixed literature
# constants (not neural-network outputs): annual rates are divided by the
# mean number of weeks in a Gregorian year.
DAYS_PER_WEEK = 7.0
WEEKS_PER_YEAR = 365.25 / DAYS_PER_WEEK

ALPHA = 0.238 * 7.0
GAMMA = 0.100 * 7.0
LAMBDA = 0.011 / WEEKS_PER_YEAR
MU_S = 0.009061 / WEEKS_PER_YEAR
MU_E = 0.010261 / WEEKS_PER_YEAR
MU_I = 0.010261 / WEEKS_PER_YEAR
MU_R = 0.009061 / WEEKS_PER_YEAR
MU_V = 0.009061 / WEEKS_PER_YEAR

FIXED_WEEKLY_PARAMETERS = {
    "alpha_E": ALPHA,
    "gamma_I": GAMMA,
    "Lambda": LAMBDA,
    "mu_S": MU_S,
    "mu_E": MU_E,
    "mu_I": MU_I,
    "mu_R": MU_R,
    "mu_V": MU_V,
}


@dataclass(frozen=True)
class DataConfig:
    season: str = "2022-23"
    start_week: int = 5
    train_end_week: int = 19
    end_week: int = 24
    use_latent_priors: bool = True

    def validate(self) -> None:
        if self.season not in SEASON_TO_LODES_YEAR:
            raise ValueError(f"No LODES matrix configured for season {self.season!r}.")
        if not (1 <= self.start_week <= self.train_end_week < self.end_week <= 52):
            raise ValueError("Expected start_week <= train_end_week < end_week <= 52.")


@dataclass(frozen=True)
class ModelConfig:
    state_hidden: tuple[int, ...] = (64, 64, 64, 64)
    beta_hidden: tuple[int, ...] = (16, 16)
    m_hidden: tuple[int, ...] = (24, 24)
    activation: str = "tanh"
    beta_min: float = 0.05
    beta_max: float = 4.00
    # Fixed and diagnostic beta reconstructions are ignored where S*I is too
    # small for stable division.
    beta_formula_denominator_floor: float = 1.0e-6
    # Huber transition point for the fixed beta-prior loss in beta/week units.
    beta_formula_huber_delta: float = 0.10
    m_min: float = 0.0
    m_max: float = 0.15


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 2026
    learning_rate: float = 1.0e-3
    minimum_learning_rate: float = 1.0e-5
    pretrain_epochs: int = 1500
    joint_epochs: int = 6000
    quick_pretrain_epochs: int = 50
    quick_joint_epochs: int = 100
    physics_ramp_epochs: int = 1000
    patience: int = 800
    lr_patience: int = 250
    lr_factor: float = 0.5
    collocation_points_per_week: int = 7
    weight_i: float = 1.0
    weight_v: float = 0.25
    weight_i_slope: float = 0.05
    weight_i_curvature: float = 0.02
    weight_i_tail: float = 0.10
    weight_i_boundary: float = 0.50
    tail_weeks: int = 5
    weight_forecast_nonincrease: float = 0.01
    weight_forecast_deceleration: float = 0.02
    weight_forecast_terminal_slope: float = 0.05
    forecast_terminal_slope_fraction: float = 0.2
    weight_s_prior: float = 0.02
    weight_e_prior: float = 0.05
    weight_r_prior: float = 0.02
    weight_physics: float = 0.15
    # Region-specific beta guidance. The fixed no-migration E-equation
    # reference is used only on training weeks; its level, slope and curvature
    # are matched separately so local peaks and declines are identifiable.
    weight_beta_formula: float = 0.5
    weight_beta_slope: float = 0.2
    weight_beta_curvature: float = 0.02
    # Do not pull regional beta curves toward a shared cross-region mean.
    weight_beta_hierarchy: float = 0.0
    weight_beta_smooth: float = 2.0e-4
    # Forecast beta has no future formula reference. Continue each region from
    # its own training-boundary slope and penalise forecast acceleration.
    weight_beta_forecast_boundary: float = 0.1
    weight_beta_forecast_curvature: float = 0.02
    beta_forecast_slope_fraction: float = 0.25
    weight_m_smooth: float = 2.0e-3
    weight_m_shrink: float = 1.0e-6
    gradient_clip_norm: float = 1.0
    record_every: int = 10


DATA = DataConfig()
MODEL = ModelConfig()
TRAINING = TrainingConfig()
