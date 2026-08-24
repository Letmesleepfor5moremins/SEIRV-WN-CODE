"""Fit and integrate independent classical ODE-SEIR and ODE-SIR baselines."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from .config import ALPHA, GAMMA, ODE, ODEConfig


@dataclass(frozen=True)
class ODEFit:
    seed: int
    predictions: dict[str, np.ndarray]
    beta: dict[str, np.ndarray]
    optimizer_cost: dict[str, np.ndarray]
    optimizer_success: dict[str, np.ndarray]


def _seir_rhs(_time, state, beta):
    susceptible, exposed, infected, recovered = state
    incidence = beta * susceptible * infected
    return np.array([
        -incidence, incidence - ALPHA * exposed,
        ALPHA * exposed - GAMMA * infected, GAMMA * infected,
    ])


def _sir_rhs(_time, state, beta):
    susceptible, infected, recovered = state
    incidence = beta * susceptible * infected
    return np.array([-incidence, incidence - GAMMA * infected, GAMMA * infected])


def _integrate(model, beta, initial, time, config):
    rhs = _seir_rhs if model == "ODE-SEIR" else _sir_rhs
    solution = solve_ivp(
        lambda t, y: rhs(t, y, beta), (float(time[0]), float(time[-1])), initial,
        t_eval=time, rtol=config.rtol, atol=config.atol,
    )
    if not solution.success or solution.y.shape[1] != len(time):
        raise RuntimeError(f"{model} integration failed: {solution.message}")
    states = np.clip(solution.y.T, 0.0, None)
    return states / np.maximum(states.sum(axis=1, keepdims=True), 1.0e-12)


def _fit_one(model, initial, time, train_idx, observed_i, config):
    i_column = 2 if model == "ODE-SEIR" else 1
    scale = max(float(np.std(observed_i[train_idx])), 0.002)

    def residual(parameter):
        states = _integrate(model, float(parameter[0]), initial, time, config)
        return (states[train_idx, i_column] - observed_i[train_idx]) / scale

    result = least_squares(
        residual, x0=np.array([config.initial_beta]),
        bounds=(np.array([config.beta_min]), np.array([config.beta_max])),
        max_nfev=config.max_nfev,
    )
    beta = float(result.x[0])
    return beta, _integrate(model, beta, initial, time, config), float(result.cost), bool(result.success)


def fit_ode_baselines(data, seed: int = 2026, config: ODEConfig = ODE) -> ODEFit:
    """Only training-week I values enter the beta fit."""
    config.validate()
    predictions, beta_values, costs, successes = {}, {}, {}, {}
    for model in ("ODE-SEIR", "ODE-SIR"):
        output = np.zeros((data.n_weeks, data.n_states, 5), dtype=np.float64)
        betas = np.zeros(data.n_states)
        model_costs = np.zeros(data.n_states)
        model_success = np.zeros(data.n_states, dtype=bool)
        for state in range(data.n_states):
            initial = data.seir_initial(state) if model == "ODE-SEIR" else data.sir_initial(state)
            beta, states, cost, success = _fit_one(
                model, initial, data.time, data.train_idx, data.i_obs[:, state], config
            )
            if model == "ODE-SEIR":
                output[:, state, :4] = states
            else:
                output[:, state, 0] = states[:, 0]
                output[:, state, 2] = states[:, 1]
                output[:, state, 3] = states[:, 2]
            betas[state], model_costs[state], model_success[state] = beta, cost, success
        predictions[model] = output
        beta_values[model] = betas
        costs[model] = model_costs
        successes[model] = model_success
    return ODEFit(seed, predictions, beta_values, costs, successes)

