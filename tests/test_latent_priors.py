"""Validate the causal no-migration S/E/R weak-prior table."""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from seirv_wn_pinn import config


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["season", "state_code", "season_week_index"]
PRIOR_NAME = "latent_compartment_priors_full_equations_no_migration.csv"
BETA_REFERENCE_NAME = "beta_reference_from_SE_data_no_migration.csv"


class LatentPriorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        wn_data = ROOT / "seirv_wn_pinn" / "data" / "processed"
        seirv_data = ROOT / "seirv_pinn" / "data" / "processed"
        cls.prior = pd.read_csv(wn_data / PRIOR_NAME)
        cls.beta_reference = pd.read_csv(wn_data / BETA_REFERENCE_NAME)
        cls.other_prior = pd.read_csv(seirv_data / PRIOR_NAME)
        cls.smooth = pd.read_csv(
            wn_data / "PINN_I_smoothed_3_seasons_complete.csv"
        )
        cls.features = pd.read_csv(wn_data / "model_input_weekly.csv")
        cls.anchors = pd.read_csv(
            wn_data / "latent_compartment_anchor_weeks1_15.csv"
        ).rename(columns={"season_week": "season_week_index"})

    def test_complete_identical_tables(self) -> None:
        self.assertEqual(len(self.prior), 3 * 9 * 52)
        self.assertFalse(self.prior.duplicated(KEYS).any())
        pd.testing.assert_frame_equal(self.prior, self.other_prior)

    def test_observation_informed_i_and_v_are_unchanged(self) -> None:
        expected = self.smooth[KEYS + ["I_PINN_smoothed_fraction"]].merge(
            self.features[KEYS + ["vax_state_pct_weekly"]],
            on=KEYS,
            validate="one_to_one",
        )
        merged = self.prior.merge(expected, on=KEYS, validate="one_to_one")
        np.testing.assert_allclose(
            merged["I_observed_smoothed_fraction"],
            merged["I_PINN_smoothed_fraction"],
            rtol=0.0,
            atol=1.0e-14,
        )
        np.testing.assert_allclose(
            merged["V_observed_fraction"],
            merged["vax_state_pct_weekly"] / 100.0,
            rtol=0.0,
            atol=1.0e-14,
        )

    def test_exact_causal_equations_and_original_anchors(self) -> None:
        week1 = self.anchors[self.anchors.season_week_index.eq(1)].set_index(
            ["season", "state_code"]
        )
        for key, group in self.prior.groupby(
            ["season", "state_code"], sort=False
        ):
            group = group.sort_values("season_week_index")
            i = group.I_observed_smoothed_fraction.to_numpy(float)
            e = group.E_prior_fraction.to_numpy(float)
            q = group.new_exposure_q_fraction_per_week.to_numpy(float)
            s = group.S_prior_fraction.to_numpy(float)
            r = group.R_prior_fraction.to_numpy(float)
            nu = group.vaccination_hazard_per_week.to_numpy(float)

            di = np.zeros_like(i)
            di[1:] = np.diff(i)
            expected_e = np.maximum(
                (di + (config.GAMMA + config.MU_I) * i) / config.ALPHA,
                0.0,
            )
            de = np.zeros_like(e)
            de[1:] = np.diff(e)
            expected_q = np.maximum(
                de + (config.ALPHA + config.MU_E) * e,
                0.0,
            )
            np.testing.assert_allclose(e, expected_e, atol=1.0e-13)
            np.testing.assert_allclose(q, expected_q, atol=1.0e-13)
            anchor = week1.loc[key]
            self.assertAlmostEqual(s[0], anchor.S_estimated_fraction)
            self.assertAlmostEqual(r[0], anchor.R_estimated_fraction)
            expected_s_next = np.maximum(
                s[:-1]
                + config.LAMBDA
                - q[:-1]
                - config.MU_S * s[:-1]
                - nu[:-1] * s[:-1],
                0.0,
            )
            expected_r_next = np.maximum(
                r[:-1]
                + config.GAMMA * i[:-1]
                - config.MU_R * r[:-1],
                0.0,
            )
            np.testing.assert_allclose(s[1:], expected_s_next, atol=1.0e-13)
            np.testing.assert_allclose(r[1:], expected_r_next, atol=1.0e-13)

    def test_nonnegative_finite_not_forced_to_simplex_and_no_migration(self) -> None:
        columns = [
            "S_prior_fraction",
            "E_prior_fraction",
            "I_observed_smoothed_fraction",
            "R_prior_fraction",
            "V_observed_fraction",
        ]
        values = self.prior[columns].to_numpy(float)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values >= 0.0).all())
        self.assertFalse(
            np.allclose(self.prior.compartment_sum_fraction, 1.0)
        )
        self.assertFalse(self.prior.migration_used_in_generation.any())
        self.assertTrue(
            self.prior.prior_method.eq(
                "causal_full_equations_no_migration_weekly_euler"
            ).all()
        )

    def test_fixed_beta_reference_uses_both_s_and_e_equations(self) -> None:
        self.assertEqual(len(self.beta_reference), 3 * 9 * 52)
        self.assertFalse(self.beta_reference.duplicated(KEYS).any())
        self.assertTrue(
            self.beta_reference.beta_reference_method.eq(
                "fixed_average_of_S_and_E_equations_no_migration_causal_difference"
            ).all()
        )
        self.assertFalse(
            self.beta_reference.migration_used_in_reference.any()
        )

    def test_training_code_slices_priors_to_training_indices(self) -> None:
        for package in ("seirv_wn_pinn", "seirv_pinn"):
            source = (ROOT / package / "training.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("data.s_prior[train]", source)
            self.assertIn("data.e_prior[train]", source)
            self.assertIn("data.r_prior[train]", source)
            self.assertNotIn("data.s_prior[data.test_idx]", source)
            self.assertNotIn("data.e_prior[data.test_idx]", source)
            self.assertNotIn("data.r_prior[data.test_idx]", source)
        wn_source = (ROOT / "seirv_wn_pinn" / "training.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("data.beta_fixed_prior[train]", wn_source)
        self.assertIn("data.beta_fixed_prior_mask[train]", wn_source)
        self.assertNotIn("data.beta_fixed_prior[data.test_idx]", wn_source)
        self.assertNotIn(
            "data.beta_fixed_prior_mask[data.test_idx]", wn_source
        )


if __name__ == "__main__":
    unittest.main()
