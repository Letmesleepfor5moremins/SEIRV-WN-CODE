# Ported from C:/Users/dell/Desktop/code20260818-1/ode_baselines.py
"""Chronological ODE-SIR and ODE-SEIR baselines.

The baselines are fitted independently for each state using only the weeks
available before the test split.  Test I values never enter optimization.
They intentionally omit vaccination and WN because their purpose is to provide
the requested classical SIR/SEIR reference models.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from .config import ALPHA, GAMMA, ODE, ODEConfig


@dataclass
class ODEBaselineResult:
    model_name: str
    tag: str
    seed: int
    prediction: dict[str, np.ndarray]
    diagnostics: pd.DataFrame


def _sigmoid(value: np.ndarray) -> np.ndarray:
    value=np.clip(value,-30.0,30.0)
    return 1.0/(1.0+np.exp(-value))


def bounded_beta(time: np.ndarray, parameters: np.ndarray,
                 parameter_end: float, config: ODEConfig) -> np.ndarray:
    count=int(config.beta_basis_count)
    centers=np.linspace(0.15,0.85,count)
    width=max(0.75/max(count,1),0.16)
    basis=np.tanh((time[:,None]/max(parameter_end,1.0)-centers[None,:])/width)
    coefficients=config.beta_coefficient_limit*np.tanh(parameters[1:count+1])
    predictor=parameters[0]+basis@coefficients
    return config.beta_min+(config.beta_max-config.beta_min)*_sigmoid(predictor)


def _integrate(rhs,time: np.ndarray,initial: np.ndarray) -> np.ndarray:
    result=solve_ivp(rhs,(float(time[0]),float(time[-1])),initial,t_eval=time,
                     method="LSODA",rtol=1e-6,atol=1e-8,max_step=0.25)
    if not result.success or result.y.shape[1]!=len(time):
        raise RuntimeError(result.message)
    states=np.clip(result.y.T,0.0,1.0)
    return states/np.maximum(states.sum(axis=1,keepdims=True),1e-8)


def _simulate(model: str,time: np.ndarray,theta: np.ndarray,
              parameter_end: float,config: ODEConfig) -> np.ndarray:
    n_beta=1+config.beta_basis_count
    if model=="SIR":
        s0,i0=theta[n_beta:n_beta+2]
        initial=np.array([s0,i0,max(1.0-s0-i0,1e-7)],dtype=float)
        initial/=initial.sum()

        def rhs(t,state):
            s,i,_=state
            beta=float(bounded_beta(np.array([t]),theta[:n_beta],parameter_end,config)[0])
            incidence=beta*s*i
            return [-incidence,incidence-GAMMA*i,GAMMA*i]
    else:
        s0,e0,i0=theta[n_beta:n_beta+3]
        initial=np.array([s0,e0,i0,max(1.0-s0-e0-i0,1e-7)],dtype=float)
        initial/=initial.sum()

        def rhs(t,state):
            s,e,i,_=state
            beta=float(bounded_beta(np.array([t]),theta[:n_beta],parameter_end,config)[0])
            incidence=beta*s*i
            return [-incidence,incidence-ALPHA*e,ALPHA*e-GAMMA*i,GAMMA*i]
    return _integrate(rhs,time,initial)


def _bounds(model: str,config: ODEConfig) -> tuple[np.ndarray,np.ndarray]:
    n_beta=1+config.beta_basis_count
    lower_beta=np.r_[-8.0,np.full(n_beta-1,-3.0)]
    upper_beta=np.r_[8.0,np.full(n_beta-1,3.0)]
    if model=="SIR":
        return np.r_[lower_beta,0.03,1e-5],np.r_[upper_beta,0.999,0.30]
    return (np.r_[lower_beta,0.03,1e-6,1e-5],
            np.r_[upper_beta,0.999,0.30,0.30])


def _initial_candidates(model: str,i0: float,count: int,
                        config: ODEConfig,seed: int) -> list[np.ndarray]:
    rng=np.random.default_rng(seed)
    n_beta=1+config.beta_basis_count
    probability=np.clip((1.5-config.beta_min)/(config.beta_max-config.beta_min),1e-4,1-1e-4)
    beta_base=float(np.log(probability/(1.0-probability)))
    output=[]
    for index in range(max(int(count),1)):
        beta=np.r_[beta_base+rng.normal(0.0,0.7),rng.normal(0.0,0.6,n_beta-1)]
        s0=(0.45,0.70,0.90)[index%3]
        start_i=float(np.clip(i0*rng.uniform(0.85,1.15),1e-5,0.25))
        if model=="SIR":
            output.append(np.r_[beta,s0,start_i])
        else:
            e0=float(np.clip(start_i*rng.uniform(0.3,1.2),1e-6,0.25))
            output.append(np.r_[beta,s0,e0,start_i])
    return output


def _fit_state(model: str,time: np.ndarray,observed: np.ndarray,
               fit_idx: np.ndarray,config: ODEConfig,starts: int,
               max_nfev: int,seed: int) -> tuple[np.ndarray,np.ndarray,float,bool,int]:
    n_beta=1+config.beta_basis_count
    parameter_end=float(time[int(fit_idx[-1])])
    scale=max(float(np.percentile(observed[fit_idx],95)-np.percentile(observed[fit_idx],5)),0.002)
    lower,upper=_bounds(model,config)

    def residual(theta):
        try:
            states=_simulate(model,time,theta,parameter_end,config)
            i_column=1 if model=="SIR" else 2
            data_residual=(states[fit_idx,i_column]-observed[fit_idx])/scale
        except (RuntimeError,ValueError,FloatingPointError,OverflowError):
            data_residual=np.full(len(fit_idx),1e3)
        beta_prior=np.sqrt(config.beta_regularization)*theta[1:n_beta]
        initial_i=theta[n_beta+1] if model=="SIR" else theta[n_beta+2]
        initial_prior=(np.sqrt(config.initial_state_regularization)
                       *(initial_i-observed[fit_idx[0]])/max(observed[fit_idx[0]],0.01))
        if model=="SIR":
            mass=max(theta[n_beta]+theta[n_beta+1]-0.999,0.0)
        else:
            mass=max(theta[n_beta]+theta[n_beta+1]+theta[n_beta+2]-0.999,0.0)
        return np.r_[data_residual,beta_prior,initial_prior,50.0*mass]

    candidates=[]
    for start in _initial_candidates(model,float(observed[fit_idx[0]]),starts,config,seed):
        try:
            result=least_squares(residual,np.clip(start,lower+1e-7,upper-1e-7),
                                 bounds=(lower,upper),loss="soft_l1",f_scale=0.7,
                                 x_scale="jac",max_nfev=int(max_nfev))
            states=_simulate(model,time,result.x,parameter_end,config)
            i_column=1 if model=="SIR" else 2
            cost=float(np.mean(((states[fit_idx,i_column]-observed[fit_idx])/scale)**2))
            candidates.append((cost,result.x,states,bool(result.success),int(result.nfev)))
        except (RuntimeError,ValueError,FloatingPointError,OverflowError):
            continue
    if not candidates:
        raise RuntimeError(f"ODE-{model} failed for one state.")
    cost,theta,states,success,nfev=min(candidates,key=lambda item:item[0])
    return theta,states,cost,success,nfev


def fit_ode_model(model: str,data,config: ODEConfig=ODE,quick: bool=False,
                  seed: int=2026) -> ODEBaselineResult:
    model=model.upper()
    if model not in {"SIR","SEIR"}:
        raise ValueError("model must be SIR or SEIR")
    # All pre-test labels may be used; no test label is visible to the fitter.
    fit_idx=np.concatenate([data.train_idx,data.validation_idx]).astype(int)
    if len(fit_idx)<3:
        raise ValueError("ODE baselines need at least three pre-test weeks.")
    starts=config.quick_starts if quick else config.starts
    max_nfev=config.quick_max_nfev if quick else config.max_nfev
    time=data.time[:,0].astype(float)
    parameter_end=float(time[int(fit_idx[-1])])
    all_states=np.zeros((data.n_weeks,data.n_states,5),dtype=np.float32)
    beta=np.zeros((data.n_weeks,data.n_states),dtype=np.float32)
    diagnostics=[]
    for state,code in enumerate(data.state_codes):
        theta,states,cost,success,nfev=_fit_state(
            model,time,data.i_obs[:,state],fit_idx,config,starts,max_nfev,
            seed=int(seed)+state+(0 if model=="SIR" else 1000),
        )
        if model=="SIR":
            all_states[:,state,0]=states[:,0]
            all_states[:,state,2]=states[:,1]
            all_states[:,state,3]=states[:,2]
        else:
            all_states[:,state,0:4]=states
        beta[:,state]=bounded_beta(time,theta[:1+config.beta_basis_count],parameter_end,config)
        diagnostics.append(dict(model=f"ODE-{model}",seed=int(seed),state_code=code,
            fit_first_week=int(data.weeks[fit_idx[0]]),fit_last_week=int(data.weeks[fit_idx[-1]]),
            test_values_in_loss=0,cost=cost,success=success,nfev=nfev,
            alpha_per_week=np.nan if model=="SIR" else ALPHA,gamma_per_week=GAMMA,
            parameters=" ".join(f"{value:.8g}" for value in theta)))
    prediction={"states":all_states,"beta":beta,
                "m":np.zeros_like(beta,dtype=np.float32)}
    return ODEBaselineResult(f"ODE-{model}",f"ode_{model.lower()}",int(seed),
                             prediction,pd.DataFrame(diagnostics))


def fit_ode_baselines(data,run_ode_sir: bool=True,run_ode_seir: bool=True,
                      config: ODEConfig=ODE,quick: bool=False,
                      seed: int=2026) -> list[ODEBaselineResult]:
    results=[]
    if run_ode_sir:
        results.append(fit_ode_model("SIR",data,config,quick,seed))
    if run_ode_seir:
        results.append(fit_ode_model("SEIR",data,config,quick,seed))
    return results

