"""TensorFlow execution checks for complete local equations and WN migration."""
from __future__ import annotations

import unittest

import numpy as np
import tensorflow as tf

from seirv_pinn import config as seirv_config
from seirv_pinn.model import SEIRVNetworkPINN
from seirv_wn_pinn import config as wn_config
from seirv_wn_pinn.model import SEIRVWNNetworkPINN
from seirv_wn_pinn.training import _fixed_beta_prior_loss


class TensorFlowFullEquationTest(unittest.TestCase):
    def setUp(self) -> None:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(2026)
        self.time = tf.constant([[0.0], [1.0], [2.0]], tf.float32)
        self.hazard = tf.fill((3, 3), tf.constant(0.01, tf.float32))
        self.graph = np.array(
            [[0.0, 0.4, 0.2], [0.4, 0.0, 0.3], [0.2, 0.3, 0.0]],
            dtype=np.float32,
        )

    @staticmethod
    def _expected_local_rhs(states, beta, hazard, config):
        s, e, i, r, v = [states[:, :, index] for index in range(5)]
        incidence = beta * s * i
        vaccination = hazard * s
        return tf.stack(
            [
                config.LAMBDA
                - incidence
                - config.MU_S * s
                - vaccination,
                incidence - (config.ALPHA + config.MU_E) * e,
                config.ALPHA * e - (config.GAMMA + config.MU_I) * i,
                config.GAMMA * i - config.MU_R * r,
                vaccination - config.MU_V * v,
            ],
            axis=-1,
        )

    def test_seirv_wn_exact_rhs_and_regional_migration(self) -> None:
        model = SEIRVWNNetworkPINN(3, 2.0, self.graph)
        prediction = model(self.time, training=False)
        diagnostics = model.physics_terms(
            self.time, self.hazard, training=False
        )
        expected = self._expected_local_rhs(
            prediction["states"], prediction["beta"], self.hazard, wn_config
        )
        np.testing.assert_allclose(
            diagnostics["local_rhs"], expected, rtol=1.0e-6, atol=1.0e-7
        )
        np.testing.assert_allclose(
            diagnostics["rhs"],
            expected + diagnostics["migration"],
            rtol=1.0e-6,
            atol=1.0e-7,
        )

    def test_migration_definition_and_conservation(self) -> None:
        model = SEIRVWNNetworkPINN(3, 2.0, self.graph)
        constant = tf.broadcast_to(
            tf.constant([[[0.6, 0.1, 0.05, 0.2, 0.05]]], tf.float32),
            (3, 3, 5),
        )
        rates = tf.constant([[0.01, 0.02, 0.03]] * 3, tf.float32)
        np.testing.assert_allclose(
            model.migration_terms(constant, rates), 0.0, atol=1.0e-7
        )
        varying = tf.random.uniform((3, 3, 5), seed=2026)
        migration = model.migration_terms(varying, rates)
        np.testing.assert_allclose(
            tf.reduce_sum(migration, axis=1), 0.0, atol=1.0e-6
        )

    def test_nonnetwork_seirv_uses_same_complete_local_rhs(self) -> None:
        model = SEIRVNetworkPINN(3, 2.0)
        prediction = model(self.time, training=False)
        diagnostics = model.physics_terms(
            self.time, self.hazard, training=False
        )
        expected = self._expected_local_rhs(
            prediction["states"],
            prediction["beta"],
            self.hazard,
            seirv_config,
        )
        np.testing.assert_allclose(
            diagnostics["rhs"], expected, rtol=1.0e-6, atol=1.0e-7
        )

    def test_independent_states_and_finite_gradients(self) -> None:
        model = SEIRVWNNetworkPINN(3, 2.0, self.graph)
        prediction = model(self.time, training=False)["states"].numpy()
        self.assertTrue(np.all((prediction >= 0.0) & (prediction <= 1.0)))
        self.assertGreater(
            float(np.max(np.abs(prediction.sum(axis=-1) - 1.0))),
            1.0e-4,
        )
        with tf.GradientTape() as tape:
            diagnostics = model.physics_terms(
                self.time, self.hazard, training=True
            )
            fixed_beta_loss, valid_fraction = _fixed_beta_prior_loss(
                model,
                self.time,
                tf.fill((3, 3), tf.constant(1.5, tf.float32)),
                tf.ones((3, 3), tf.bool),
                wn_config.MODEL,
                True,
            )
            loss = (
                diagnostics["physics"]
                + fixed_beta_loss
                + diagnostics["beta_smooth"]
                + diagnostics["m_smooth"]
            )
        gradients = tape.gradient(loss, model.trainable_variables)
        finite = [
            bool(tf.reduce_all(tf.math.is_finite(value)).numpy())
            for value in gradients
            if value is not None
        ]
        self.assertTrue(finite)
        self.assertTrue(all(finite))
        self.assertAlmostEqual(float(valid_fraction.numpy()), 1.0)
        self.assertIn("beta_dynamic_equation", diagnostics)
        self.assertNotIn("beta_formula_loss", diagnostics)


if __name__ == "__main__":
    unittest.main()
