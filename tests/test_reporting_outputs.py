"""Smoke tests for per-region figures and combined phase metrics."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import pandas as pd

from seirv_pinn import reporting as seirv_reporting
from seirv_wn_pinn import reporting as wn_reporting


class ReportingOutputTest(unittest.TestCase):
    def setUp(self) -> None:
        weeks = np.arange(1, 7, dtype=np.int32)
        train = np.arange(0, 4, dtype=np.int32)
        test = np.arange(4, 6, dtype=np.int32)
        population = np.full((6, 2), 100_000.0)
        i_obs = np.array(
            [
                [0.02, 0.03],
                [0.03, 0.04],
                [0.04, 0.05],
                [0.05, 0.04],
                [0.04, 0.03],
                [0.03, 0.02],
            ]
        )
        self.data = SimpleNamespace(
            season="2022-23",
            weeks=weeks,
            train_idx=train,
            test_idx=test,
            population=population,
            i_obs=i_obs,
            state_codes=("DE", "DC"),
            n_states=2,
            split_name=lambda k: "train" if int(k) <= 3 else "test",
        )
        states = np.full((6, 2, 5), 0.1, dtype=float)
        states[:, :, 2] = i_obs * 1.02
        self.prediction = {
            "states": states,
            "beta": np.full((6, 2), 1.2),
            "beta_fixed_prior": np.full((6, 2), 1.1),
            "beta_fixed_prior_valid": np.ones((6, 2)),
            "beta_dynamic_equation": np.full((6, 2), 1.3),
            "beta_dynamic_from_s": np.full((6, 2), 1.25),
            "beta_dynamic_from_e": np.full((6, 2), 1.35),
            "beta_dynamic_valid": np.ones((6, 2)),
            "m": np.full((6, 2), 0.01),
        }
        self.fit = SimpleNamespace(seed=2026)
        self.migration = pd.DataFrame(
            [
                {
                    "state_code": code,
                    "season_week_index": int(week),
                    "migration_I_fraction_per_week": 0.001 * state,
                }
                for state, code in enumerate(self.data.state_codes)
                for week in weeks
            ]
        )

    def test_combined_metric_csv_schema(self) -> None:
        for reporting in (wn_reporting, seirv_reporting):
            frame = reporting.all_phase_metric_frame(
                self.data, self.fit, self.prediction
            )
            self.assertEqual(set(frame.phase), {"training", "forecast"})
            self.assertEqual(len(frame), 2 * (2 + 1))
            self.assertTrue(
                {
                    "NRMSE_by_observed_mean",
                    "MAPE_percent",
                    "MAE_fraction",
                    "RMSE_fraction",
                    "Bias_fraction",
                    "R2",
                }.issubset(frame.columns)
            )

    def test_each_region_receives_independent_figures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            wn_reporting.save_region_plots(
                self.data,
                self.prediction,
                self.migration,
                root / "wn",
            )
            seirv_reporting.save_region_plots(
                self.data, self.prediction, root / "seirv"
            )
            for code in self.data.state_codes:
                for stem in ("I_prediction", "beta", "m", "migration_I"):
                    self.assertTrue((root / "wn" / code / f"{stem}.png").is_file())
                    self.assertTrue((root / "wn" / code / f"{stem}.pdf").is_file())
                for stem in ("I_prediction", "beta"):
                    self.assertTrue((root / "seirv" / code / f"{stem}.png").is_file())
                    self.assertTrue((root / "seirv" / code / f"{stem}.pdf").is_file())


if __name__ == "__main__":
    unittest.main()
