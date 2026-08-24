"""Independent SEIRV PINN training loop; test labels never enter a loss."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import MODEL, TRAINING, ModelConfig, TrainingConfig
from .model import SEIRVNetworkPINN


@dataclass
class FitResult:
    model: SEIRVNetworkPINN
    seed: int
    best_epoch: int
    best_objective: float
    history: pd.DataFrame


def _scale(values: np.ndarray, floor: float) -> tf.Tensor:
    spread = (
        np.nanpercentile(values, 95, axis=0)
        - np.nanpercentile(values, 5, axis=0)
    )
    return tf.constant(
        np.maximum(spread, float(floor))[None, :], tf.float32
    )


def _masked_scale(
    values: np.ndarray, mask: np.ndarray, floor: float
) -> tf.Tensor:
    if not np.any(mask):
        return tf.constant(
            np.full((1, values.shape[1]), float(floor)), tf.float32
        )
    masked = np.where(mask, values, np.nan)
    spread = (
        np.nanpercentile(masked, 95, axis=0)
        - np.nanpercentile(masked, 5, axis=0)
    )
    spread = np.where(np.isfinite(spread), spread, float(floor))
    return tf.constant(
        np.maximum(spread, float(floor))[None, :], tf.float32
    )


def _safe_mean_square(values) -> tf.Tensor:
    values = tf.cast(values, tf.float32)
    return tf.cond(
        tf.size(values) > 0,
        lambda: tf.reduce_mean(tf.square(values)),
        lambda: tf.constant(0.0, tf.float32),
    )


def _observation_loss(
    model,
    time,
    infected,
    vaccinated,
    infected_scale,
    vaccinated_scale,
    training: bool,
    tail_weeks: int,
):
    states = model(time, training=training)["states"]
    infected_prediction = states[:, :, 2]
    vaccinated_prediction = states[:, :, 4]
    infected_level = tf.reduce_mean(
        tf.square((infected_prediction - infected) / infected_scale)
    )
    vaccinated_level = tf.reduce_mean(
        tf.square((vaccinated_prediction - vaccinated) / vaccinated_scale)
    )

    tail_weeks = max(int(tail_weeks), 3)
    tail_prediction = infected_prediction[-tail_weeks:]
    tail_observed = infected[-tail_weeks:]
    prediction_slope = tail_prediction[1:] - tail_prediction[:-1]
    observed_slope = tail_observed[1:] - tail_observed[:-1]
    infected_slope = _safe_mean_square(
        (prediction_slope - observed_slope) / infected_scale
    )
    prediction_curvature = prediction_slope[1:] - prediction_slope[:-1]
    observed_curvature = observed_slope[1:] - observed_slope[:-1]
    infected_curvature = _safe_mean_square(
        (prediction_curvature - observed_curvature) / infected_scale
    )
    infected_tail = tf.reduce_mean(
        tf.square((tail_prediction - tail_observed) / infected_scale)
    )
    infected_boundary = tf.reduce_mean(
        tf.square(
            (infected_prediction[-1:] - infected[-1:]) / infected_scale
        )
    )
    return (
        infected_level,
        vaccinated_level,
        infected_slope,
        infected_curvature,
        infected_tail,
        infected_boundary,
    )


def _latent_prior_loss(
    model,
    time,
    susceptible,
    exposed,
    recovered,
    mask,
    susceptible_scale,
    exposed_scale,
    recovered_scale,
    training: bool,
):
    states = model(time, training=training)["states"]
    weight = tf.cast(mask, tf.float32)
    denominator = tf.maximum(tf.reduce_sum(weight), 1.0)

    def masked_mse(prediction, target, scale):
        error = tf.square((prediction - target) / scale) * weight
        return tf.reduce_sum(error) / denominator

    return (
        masked_mse(states[:, :, 0], susceptible, susceptible_scale),
        masked_mse(states[:, :, 1], exposed, exposed_scale),
        masked_mse(states[:, :, 3], recovered, recovered_scale),
    )


def _forecast_shape_loss(
    model,
    time,
    infected_scale,
    boundary_slope,
    terminal_slope_fraction: float,
    training: bool,
):
    infected_prediction = model(time, training=training)["states"][:, :, 2]
    slope = infected_prediction[1:] - infected_prediction[:-1]
    curvature = slope[1:] - slope[:-1]
    nonincrease = _safe_mean_square(
        tf.nn.relu(slope) / infected_scale
    )
    deceleration = _safe_mean_square(
        tf.nn.relu(-curvature) / infected_scale
    )
    target = (
        tf.cast(terminal_slope_fraction, tf.float32)
        * tf.cast(boundary_slope, tf.float32)
    )
    terminal_slope = _safe_mean_square(
        (slope[-1:] - target) / infected_scale
    )
    return nonincrease, deceleration, terminal_slope


def _apply_step(optimizer, loss, variables, tape, clip_norm: float) -> None:
    gradients = tape.gradient(loss, variables)
    pairs = [
        (gradient, variable)
        for gradient, variable in zip(gradients, variables)
        if gradient is not None
    ]
    if not pairs:
        raise RuntimeError("No TensorFlow gradients were produced.")
    gradients, variables = zip(*pairs)
    gradients, _ = tf.clip_by_global_norm(gradients, clip_norm)
    optimizer.apply_gradients(zip(gradients, variables))


def _data_objective(
    config: TrainingConfig,
    losses,
    prior_losses,
) -> tf.Tensor:
    li, lv, ldi, ld2i, ltail, lboundary = losses
    ls_prior, le_prior, lr_prior = prior_losses
    return (
        config.weight_i * li
        + config.weight_v * lv
        + config.weight_i_slope * ldi
        + config.weight_i_curvature * ld2i
        + config.weight_i_tail * ltail
        + config.weight_i_boundary * lboundary
        + config.weight_s_prior * ls_prior
        + config.weight_e_prior * le_prior
        + config.weight_r_prior * lr_prior
    )


def train_seirv(
    data,
    model_config: ModelConfig = MODEL,
    training_config: TrainingConfig = TRAINING,
    quick: bool = False,
) -> FitResult:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(training_config.seed)
    model = SEIRVNetworkPINN(
        data.n_states,
        float(data.time[-1, 0]),
        model_config,
        name="seirv_pinn",
    )

    train = data.train_idx
    train_time = tf.constant(data.time[train])
    infected = tf.constant(data.i_obs[train])
    vaccinated = tf.constant(data.v_obs[train])
    susceptible = tf.constant(data.s_prior[train])
    exposed = tf.constant(data.e_prior[train])
    recovered = tf.constant(data.r_prior[train])
    prior_mask = tf.constant(data.latent_prior_mask[train])

    infected_scale = _scale(data.i_obs[train], 0.002)
    vaccinated_scale = _scale(data.v_obs[train], 0.025)
    susceptible_scale = _masked_scale(
        data.s_prior[train], data.latent_prior_mask[train], 0.025
    )
    exposed_scale = _masked_scale(
        data.e_prior[train], data.latent_prior_mask[train], 0.005
    )
    recovered_scale = _masked_scale(
        data.r_prior[train], data.latent_prior_mask[train], 0.025
    )

    dense_time, dense_hazard = data.collocation_inputs(
        data.train_end_index,
        training_config.collocation_points_per_week,
    )
    dense_time = tf.constant(dense_time)
    dense_hazard = tf.constant(dense_hazard)
    forecast_time = tf.constant(data.time[data.train_end_index :])
    observed_boundary_slope = infected[-1:] - infected[-2:-1]

    pretrain_epochs = (
        training_config.quick_pretrain_epochs
        if quick
        else training_config.pretrain_epochs
    )
    joint_epochs = (
        training_config.quick_joint_epochs
        if quick
        else training_config.joint_epochs
    )
    history_rows: list[dict] = []
    optimizer = tf.keras.optimizers.Adam(training_config.learning_rate)

    for epoch in range(1, pretrain_epochs + 1):
        with tf.GradientTape() as tape:
            losses = _observation_loss(
                model,
                train_time,
                infected,
                vaccinated,
                infected_scale,
                vaccinated_scale,
                True,
                training_config.tail_weeks,
            )
            prior_losses = _latent_prior_loss(
                model,
                train_time,
                susceptible,
                exposed,
                recovered,
                prior_mask,
                susceptible_scale,
                exposed_scale,
                recovered_scale,
                True,
            )
            total = _data_objective(
                training_config, losses, prior_losses
            )
        _apply_step(
            optimizer,
            total,
            model.trainable_variables,
            tape,
            training_config.gradient_clip_norm,
        )
        if (
            epoch in (1, pretrain_epochs)
            or epoch % training_config.record_every == 0
        ):
            li, lv, ldi, ld2i, ltail, lboundary = losses
            ls_prior, le_prior, lr_prior = prior_losses
            history_rows.append(
                dict(
                    phase="data_pretrain",
                    epoch=epoch,
                    total=float(total.numpy()),
                    i=float(li.numpy()),
                    v=float(lv.numpy()),
                    i_slope=float(ldi.numpy()),
                    i_curvature=float(ld2i.numpy()),
                    i_tail=float(ltail.numpy()),
                    i_boundary=float(lboundary.numpy()),
                    s_prior=float(ls_prior.numpy()),
                    e_prior=float(le_prior.numpy()),
                    r_prior=float(lr_prior.numpy()),
                    physics=np.nan,
                    forecast_nonincrease=np.nan,
                    forecast_deceleration=np.nan,
                    forecast_terminal_slope=np.nan,
                    beta_hierarchy=np.nan,
                    beta_smooth=np.nan,
                    physics_weight=0.0,
                )
            )

    best_objective = np.inf
    best_weights = None
    best_epoch = -1
    no_improvement = 0
    best_lr_objective = np.inf
    no_lr_improvement = 0
    ramp_epochs = max(
        min(training_config.physics_ramp_epochs, joint_epochs), 1
    )
    optimizer = tf.keras.optimizers.Adam(training_config.learning_rate)

    for epoch in range(1, joint_epochs + 1):
        physics_weight = training_config.weight_physics * min(
            epoch / ramp_epochs, 1.0
        )
        with tf.GradientTape() as tape:
            losses = _observation_loss(
                model,
                train_time,
                infected,
                vaccinated,
                infected_scale,
                vaccinated_scale,
                True,
                training_config.tail_weeks,
            )
            prior_losses = _latent_prior_loss(
                model,
                train_time,
                susceptible,
                exposed,
                recovered,
                prior_mask,
                susceptible_scale,
                exposed_scale,
                recovered_scale,
                True,
            )
            if (
                training_config.weight_forecast_nonincrease > 0.0
                or training_config.weight_forecast_deceleration > 0.0
                or training_config.weight_forecast_terminal_slope > 0.0
            ):
                (
                    forecast_nonincrease,
                    forecast_deceleration,
                    forecast_terminal,
                ) = _forecast_shape_loss(
                    model,
                    forecast_time,
                    infected_scale,
                    observed_boundary_slope,
                    training_config.forecast_terminal_slope_fraction,
                    True,
                )
            else:
                forecast_nonincrease = tf.constant(0.0, tf.float32)
                forecast_deceleration = tf.constant(0.0, tf.float32)
                forecast_terminal = tf.constant(0.0, tf.float32)

            physics = model.physics_terms(
                dense_time, dense_hazard, True
            )
            total = (
                _data_objective(training_config, losses, prior_losses)
                + training_config.weight_forecast_nonincrease
                * forecast_nonincrease
                + training_config.weight_forecast_deceleration
                * forecast_deceleration
                + training_config.weight_forecast_terminal_slope
                * forecast_terminal
                + physics_weight * physics["physics"]
                + training_config.weight_beta_hierarchy
                * physics["beta_hierarchy"]
                + training_config.weight_beta_smooth
                * physics["beta_smooth"]
            )
        selection_objective = float(total.numpy())
        if epoch >= ramp_epochs:
            if selection_objective < best_lr_objective - 1.0e-7:
                best_lr_objective = selection_objective
                no_lr_improvement = 0
            else:
                no_lr_improvement += 1

        if (
            epoch >= ramp_epochs
            and selection_objective < best_objective - 1.0e-7
        ):
            best_objective = selection_objective
            best_weights = model.get_weights()
            best_epoch = epoch
            no_improvement = 0
        elif epoch >= ramp_epochs:
            no_improvement += 1

        _apply_step(
            optimizer,
            total,
            model.trainable_variables,
            tape,
            training_config.gradient_clip_norm,
        )

        if (
            epoch in (1, joint_epochs)
            or epoch % training_config.record_every == 0
        ):
            li, lv, ldi, ld2i, ltail, lboundary = losses
            ls_prior, le_prior, lr_prior = prior_losses
            history_rows.append(
                dict(
                    phase="joint_pinn",
                    epoch=epoch,
                    total=selection_objective,
                    i=float(li.numpy()),
                    v=float(lv.numpy()),
                    i_slope=float(ldi.numpy()),
                    i_curvature=float(ld2i.numpy()),
                    i_tail=float(ltail.numpy()),
                    i_boundary=float(lboundary.numpy()),
                    s_prior=float(ls_prior.numpy()),
                    e_prior=float(le_prior.numpy()),
                    r_prior=float(lr_prior.numpy()),
                    physics=float(physics["physics"].numpy()),
                    forecast_nonincrease=float(
                        forecast_nonincrease.numpy()
                    ),
                    forecast_deceleration=float(
                        forecast_deceleration.numpy()
                    ),
                    forecast_terminal_slope=float(
                        forecast_terminal.numpy()
                    ),
                    beta_hierarchy=float(
                        physics["beta_hierarchy"].numpy()
                    ),
                    beta_smooth=float(
                        physics["beta_smooth"].numpy()
                    ),
                    physics_weight=float(physics_weight),
                )
            )

        if (
            epoch >= ramp_epochs
            and no_lr_improvement >= training_config.lr_patience
        ):
            current_rate = float(optimizer.learning_rate.numpy())
            optimizer.learning_rate.assign(
                max(
                    current_rate * training_config.lr_factor,
                    training_config.minimum_learning_rate,
                )
            )
            no_lr_improvement = 0
        if (
            epoch >= ramp_epochs
            and best_weights is not None
            and no_improvement >= training_config.patience
        ):
            break

    if best_weights is None:
        raise RuntimeError("No physics-trained checkpoint was selected.")
    model.set_weights(best_weights)
    return FitResult(
        model=model,
        seed=training_config.seed,
        best_epoch=best_epoch,
        best_objective=float(best_objective),
        history=pd.DataFrame(history_rows),
    )


def direct_prediction(fit: FitResult, data) -> dict[str, np.ndarray]:
    """The only prediction path: one direct neural-network evaluation."""
    output = fit.model(tf.constant(data.time), training=False)
    return {key: value.numpy() for key, value in output.items()}
