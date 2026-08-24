"""Regression locks for original parameters and untouched ODE baselines."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
from pathlib import Path
import unittest

from ode_baselines import config as ode_config
from seirv_pinn import config as seirv_config
from seirv_wn_pinn import config as wn_config


ROOT = Path(__file__).resolve().parents[1]


ODE_SHA256 = {
    "__init__.py": "2ACB8DA5F0458F92F932B977C6AAF49485984C04495E5095BE58A20500D48C44",
    "config.py": "96F7629D2FC93989D444023C9D2CE33BFBA41D8AC4AE58DE85194E8B7BA1384A",
    "data.py": "2986C260F075A28BE44A6C1F28B6E5E8348A25B2FB5E955FD8112501EE58F50D",
    "model.py": "CFCA73030C3310482FA5602531BF24055C6CB55047B252131DA948892AE36F27",
    "ode_from_code20260818_1.py": "F5AB207D29F49CA37805D43193C4FD278AA01FDB7A65BAFB3B76D9BAE045B1BB",
    "reporting_from_ode18.py": "403EA1B1CDF7F65BDA33C9BA5338A1B66F6C8C916BDF3E480A99CF22F9FF5245",
    "reporting.py": "F5D99003BF7F251A943510714E657B1BB0AFDB5F172E836CC91E43A9AA1D2851",
    "run_ode_baselines.py": "7DAA757D848C8AA53DCFF3E2605543B3A098A17F2B3D0599ADBCA13C3E4978CA",
}


class ParameterAndODERegressionTest(unittest.TestCase):
    def test_original_alpha_gamma_are_unchanged_everywhere(self) -> None:
        for config in (wn_config, seirv_config, ode_config):
            self.assertEqual(config.ALPHA, 0.238 * 7.0)
            self.assertEqual(config.GAMMA, 0.100 * 7.0)

    def test_wn_hyperparameters_and_beta_shape_controls(self) -> None:
        self.assertEqual(
            asdict(wn_config.MODEL),
            {
                "state_hidden": (64, 64, 64, 64),
                "beta_hidden": (16, 16),
                "m_hidden": (24, 24),
                "activation": "tanh",
                "beta_min": 0.05,
                "beta_max": 4.0,
                "beta_formula_denominator_floor": 1.0e-6,
                "beta_formula_huber_delta": 0.10,
                "m_min": 0.0,
                "m_max": 0.15,
            },
        )
        self.assertEqual(
            asdict(wn_config.TRAINING),
            {
                "seed": 2026,
                "learning_rate": 1.0e-3,
                "minimum_learning_rate": 1.0e-5,
                "pretrain_epochs": 1500,
                "joint_epochs": 6000,
                "quick_pretrain_epochs": 50,
                "quick_joint_epochs": 100,
                "physics_ramp_epochs": 1000,
                "patience": 800,
                "lr_patience": 250,
                "lr_factor": 0.5,
                "collocation_points_per_week": 7,
                "weight_i": 1.0,
                "weight_v": 0.25,
                "weight_i_slope": 0.05,
                "weight_i_curvature": 0.02,
                "weight_i_tail": 0.10,
                "weight_i_boundary": 0.50,
                "tail_weeks": 5,
                "weight_forecast_nonincrease": 0.01,
                "weight_forecast_deceleration": 0.02,
                "weight_forecast_terminal_slope": 0.05,
                "forecast_terminal_slope_fraction": 0.2,
                "weight_s_prior": 0.02,
                "weight_e_prior": 0.05,
                "weight_r_prior": 0.02,
                "weight_physics": 0.15,
                "weight_beta_formula": 0.5,
                "weight_beta_slope": 0.2,
                "weight_beta_curvature": 0.02,
                "weight_beta_hierarchy": 0.0,
                "weight_beta_smooth": 2.0e-4,
                "weight_beta_forecast_boundary": 0.1,
                "weight_beta_forecast_curvature": 0.02,
                "beta_forecast_slope_fraction": 0.25,
                "weight_m_smooth": 2.0e-3,
                "weight_m_shrink": 1.0e-6,
                "gradient_clip_norm": 1.0,
                "record_every": 10,
            },
        )

    def test_seirv_model_and_training_hyperparameters_are_unchanged(self) -> None:
        self.assertEqual(
            asdict(seirv_config.MODEL),
            {
                "state_hidden": (64, 64, 64, 64),
                "beta_hidden": (16, 16),
                "activation": "tanh",
                "beta_min": 0.05,
                "beta_max": 4.0,
            },
        )
        self.assertEqual(
            asdict(seirv_config.TRAINING),
            {
                "seed": 2026,
                "learning_rate": 1.0e-3,
                "minimum_learning_rate": 1.0e-5,
                "pretrain_epochs": 1500,
                "joint_epochs": 6000,
                "quick_pretrain_epochs": 50,
                "quick_joint_epochs": 100,
                "physics_ramp_epochs": 1000,
                "patience": 800,
                "lr_patience": 250,
                "lr_factor": 0.5,
                "collocation_points_per_week": 7,
                "weight_i": 1.0,
                "weight_v": 0.25,
                "weight_i_slope": 0.05,
                "weight_i_curvature": 0.02,
                "weight_i_tail": 0.10,
                "weight_i_boundary": 0.50,
                "tail_weeks": 5,
                "weight_forecast_nonincrease": 0.01,
                "weight_forecast_deceleration": 0.02,
                "weight_forecast_terminal_slope": 0.01,
                "forecast_terminal_slope_fraction": 0.10,
                "weight_s_prior": 0.02,
                "weight_e_prior": 0.05,
                "weight_r_prior": 0.02,
                "weight_physics": 0.15,
                "weight_beta_hierarchy": 1.0e-4,
                "weight_beta_smooth": 2.0e-4,
                "gradient_clip_norm": 1.0,
                "record_every": 10,
            },
        )

    def test_ode_source_files_are_byte_identical_to_the_original(self) -> None:
        folder = ROOT / "ode_baselines"
        for name, expected in ODE_SHA256.items():
            digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
            self.assertEqual(digest.upper(), expected, name)

    def test_new_rates_are_fixed_weekly_constants(self) -> None:
        expected = {
            "alpha_E": 0.238 * 7.0,
            "gamma_I": 0.100 * 7.0,
            "Lambda": 0.011 / (365.25 / 7.0),
            "mu_S": 0.009061 / (365.25 / 7.0),
            "mu_E": 0.010261 / (365.25 / 7.0),
            "mu_I": 0.010261 / (365.25 / 7.0),
            "mu_R": 0.009061 / (365.25 / 7.0),
            "mu_V": 0.009061 / (365.25 / 7.0),
        }
        self.assertEqual(wn_config.FIXED_WEEKLY_PARAMETERS, expected)
        self.assertEqual(seirv_config.FIXED_WEEKLY_PARAMETERS, expected)


if __name__ == "__main__":
    unittest.main()
