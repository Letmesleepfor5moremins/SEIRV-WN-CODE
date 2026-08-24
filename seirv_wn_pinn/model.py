"""Standalone SEIRV-WN PINN with time-varying beta and migration."""
from __future__ import annotations

import tensorflow as tf

from .config import (
    ALPHA,
    GAMMA,
    LAMBDA,
    MODEL,
    MU_E,
    MU_I,
    MU_R,
    MU_S,
    MU_V,
    ModelConfig,
)


class SEIRVWNNetworkPINN(tf.keras.Model):
    """Direct time-to-state PINN whose residual includes LODES-weighted WN."""

    def __init__(
        self,
        n_states: int,
        time_end: float,
        graph_weights,
        config: ModelConfig = MODEL,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.n_states = int(n_states)
        self.time_end = tf.constant(max(float(time_end), 1.0), tf.float32)
        self.graph_weights = tf.constant(graph_weights, tf.float32)
        self.config = config

        self.state_layers = [
            tf.keras.layers.Dense(width, activation=config.activation)
            for width in config.state_hidden
        ]
        self.state_output = tf.keras.layers.Dense(self.n_states * 5)
        # Each region owns a complete beta network.  The nonlinear hidden
        # representation is therefore not shared across regions.
        self.beta_networks = [
            tf.keras.Sequential(
                [
                    *[
                        tf.keras.layers.Dense(
                            width, activation=config.activation
                        )
                        for width in config.beta_hidden
                    ],
                    tf.keras.layers.Dense(1),
                ],
                name=f"beta_network_{state_index}",
            )
            for state_index in range(self.n_states)
        ]
        self.m_layers = [
            tf.keras.layers.Dense(width, activation=config.activation)
            for width in config.m_hidden
        ]
        self.m_output = tf.keras.layers.Dense(self.n_states)

    def call(self, time, training: bool = False):
        time = tf.cast(time, tf.float32)
        tau = 2.0 * time / self.time_end - 1.0

        hidden = tau
        for layer in self.state_layers:
            hidden = layer(hidden, training=training)
        logits = self.state_output(hidden, training=training)
        # Independent outputs keep every compartment non-negative without
        # forcing S+E+I+R+V=1, which is incompatible with recruitment and
        # compartment-specific removal terms.
        states = tf.nn.sigmoid(
            tf.reshape(logits, (-1, self.n_states, 5))
        )

        beta_logits = tf.concat(
            [
                network(tau, training=training)
                for network in self.beta_networks
            ],
            axis=1,
        )
        beta = self.config.beta_min + (
            self.config.beta_max - self.config.beta_min
        ) * tf.nn.sigmoid(beta_logits)

        hidden = tau
        for layer in self.m_layers:
            hidden = layer(hidden, training=training)
        migration_rate = self.config.m_min + (
            self.config.m_max - self.config.m_min
        ) * tf.nn.sigmoid(self.m_output(hidden, training=training))
        return {"states": states, "beta": beta, "m": migration_rate}

    def migration_terms(self, states, migration_rate):
        """Return WN contributions for S/E/I/R/V at each time and state."""
        pair_rate = tf.sqrt(
            tf.maximum(
                migration_rate[:, :, None] * migration_rate[:, None, :],
                0.0,
            )
        )
        adjacency = self.graph_weights[None, :, :] * pair_rate
        laplacian = adjacency - tf.linalg.diag(
            tf.reduce_sum(adjacency, axis=2)
        )
        return tf.einsum("bij,bjq->biq", laplacian, states)

    def physics_terms(self, time, vaccination_hazard, training: bool = True):
        time = tf.cast(time, tf.float32)
        vaccination_hazard = tf.cast(vaccination_hazard, tf.float32)
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(time)
            output = self(time, training=training)
            states = output["states"]
            beta = output["beta"]
            migration_rate = output["m"]

        options = {"unconnected_gradients": tf.UnconnectedGradients.ZERO}
        d_states = tf.squeeze(tape.batch_jacobian(states, time, **options), -1)
        d_beta = tf.squeeze(tape.batch_jacobian(beta, time, **options), -1)
        d_m = tf.squeeze(
            tape.batch_jacobian(migration_rate, time, **options), -1
        )
        del tape

        susceptible, exposed, infected, recovered, vaccinated = [
            states[:, :, index] for index in range(5)
        ]
        incidence = beta * susceptible * infected
        vaccination = vaccination_hazard * susceptible
        local_rhs = tf.stack(
            [
                LAMBDA
                - incidence
                - MU_S * susceptible
                - vaccination,
                incidence - (ALPHA + MU_E) * exposed,
                ALPHA * exposed - (GAMMA + MU_I) * infected,
                GAMMA * infected - MU_R * recovered,
                vaccination - MU_V * vaccinated,
            ],
            axis=-1,
        )
        migration = self.migration_terms(states, migration_rate)

        # The same incidence beta*S*I can be reconstructed independently from
        # the S and E equations:
        #   incidence_S = Lambda - mu_S*S - vaccination
        #                 + migration_S - dS/dt
        #   incidence_E = dE/dt + (alpha+mu_E)*E - migration_E
        # Their robust average is retained only as a moving equation diagnostic.
        # The actual beta-network target is a fixed pre-training prior supplied
        # by training.py, so this diagnostic cannot move the training target.
        incidence_from_s = (
            LAMBDA
            - MU_S * susceptible
            - vaccination
            + migration[:, :, 0]
            - d_states[:, :, 0]
        )
        incidence_from_e = (
            d_states[:, :, 1]
            + (ALPHA + MU_E) * exposed
            - migration[:, :, 1]
        )
        incidence_formula = 0.5 * (incidence_from_s + incidence_from_e)
        beta_denominator = susceptible * infected
        valid_beta_formula = tf.cast(
            tf.logical_and(
                beta_denominator
                > tf.cast(
                    self.config.beta_formula_denominator_floor, tf.float32
                ),
                incidence_formula > 0.0,
            ),
            tf.float32,
        )

        beta_formula_from_s = incidence_from_s / (
            beta_denominator
            + tf.cast(self.config.beta_formula_denominator_floor, tf.float32)
        )
        beta_formula_from_e = incidence_from_e / (
            beta_denominator
            + tf.cast(self.config.beta_formula_denominator_floor, tf.float32)
        )
        beta_formula = incidence_formula / (
            beta_denominator
            + tf.cast(self.config.beta_formula_denominator_floor, tf.float32)
        )
        beta_formula = tf.clip_by_value(
            beta_formula,
            self.config.beta_min,
            self.config.beta_max,
        )
        beta_dynamic_equation = tf.stop_gradient(beta_formula)

        rhs = local_rhs + migration
        residual = d_states - rhs
        scale = tf.stop_gradient(
            tf.sqrt(tf.reduce_mean(tf.square(rhs), axis=(0, 1))) + 0.02
        )
        physics = tf.reduce_mean(
            tf.square(residual / scale[None, None, :])
        )

        beta_span = max(
            self.config.beta_max - self.config.beta_min, 1.0e-8
        )
        m_span = max(self.config.m_max - self.config.m_min, 1.0e-8)
        beta_mean = tf.reduce_mean(beta, axis=1, keepdims=True)

        incidence_scale = tf.stop_gradient(
            tf.sqrt(
                tf.reduce_mean(
                    tf.square(0.5 * (incidence_from_s + incidence_from_e))
                )
            )
            + 1.0e-4
        )
        incidence_consistency = tf.reduce_mean(
            tf.square(
                (incidence_from_s - incidence_from_e) / incidence_scale
            )
        )
        return {
            "physics": physics,
            "beta_dynamic_equation": beta_dynamic_equation,
            "beta_dynamic_from_s": tf.stop_gradient(beta_formula_from_s),
            "beta_dynamic_from_e": tf.stop_gradient(beta_formula_from_e),
            "beta_dynamic_valid": tf.stop_gradient(valid_beta_formula),
            "beta_dynamic_valid_fraction": tf.reduce_mean(
                valid_beta_formula
            ),
            "incidence_from_s": tf.stop_gradient(incidence_from_s),
            "incidence_from_e": tf.stop_gradient(incidence_from_e),
            "incidence_consistency": incidence_consistency,
            "beta_hierarchy": tf.reduce_mean(
                tf.square((beta - beta_mean) / beta_span)
            ),
            "beta_smooth": tf.reduce_mean(tf.square(d_beta / beta_span)),
            "m_smooth": tf.reduce_mean(tf.square(d_m / m_span)),
            "m_shrink": tf.reduce_mean(
                tf.square(migration_rate / m_span)
            ),
            "migration": migration,
            "local_rhs": local_rhs,
            "rhs": rhs,
            "residual": residual,
        }
