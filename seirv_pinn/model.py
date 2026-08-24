"""Standalone SEIRV PINN with time-varying beta and no migration."""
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


class SEIRVNetworkPINN(tf.keras.Model):
    """Direct time-to-state PINN with no graph or migration parameters."""

    def __init__(
        self,
        n_states: int,
        time_end: float,
        config: ModelConfig = MODEL,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.n_states = int(n_states)
        self.time_end = tf.constant(max(float(time_end), 1.0), tf.float32)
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
        return {"states": states, "beta": beta}

    def physics_terms(self, time, vaccination_hazard, training: bool = True):
        time = tf.cast(time, tf.float32)
        vaccination_hazard = tf.cast(vaccination_hazard, tf.float32)
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(time)
            output = self(time, training=training)
            states = output["states"]
            beta = output["beta"]

        options = {"unconnected_gradients": tf.UnconnectedGradients.ZERO}
        d_states = tf.squeeze(tape.batch_jacobian(states, time, **options), -1)
        d_beta = tf.squeeze(tape.batch_jacobian(beta, time, **options), -1)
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
        residual = d_states - local_rhs
        scale = tf.stop_gradient(
            tf.sqrt(tf.reduce_mean(tf.square(local_rhs), axis=(0, 1))) + 0.02
        )
        physics = tf.reduce_mean(
            tf.square(residual / scale[None, None, :])
        )

        beta_span = max(
            self.config.beta_max - self.config.beta_min, 1.0e-8
        )
        beta_mean = tf.reduce_mean(beta, axis=1, keepdims=True)
        return {
            "physics": physics,
            "beta_hierarchy": tf.reduce_mean(
                tf.square((beta - beta_mean) / beta_span)
            ),
            "beta_smooth": tf.reduce_mean(tf.square(d_beta / beta_span)),
            "local_rhs": local_rhs,
            "rhs": local_rhs,
            "residual": residual,
        }
