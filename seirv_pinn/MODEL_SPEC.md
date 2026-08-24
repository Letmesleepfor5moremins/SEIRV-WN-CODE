# SEIRV mathematical specification

This package trains only the non-network SEIRV model. It contains no graph,
migration layer, migration rate, or migration loss. The direct neural network
maps time to five compartments and state-specific transmission:

\[
t\mapsto(S_i,E_i,I_i,R_i,V_i),\qquad t\mapsto\beta_i(t).
\]

Independent sigmoid outputs enforce non-negativity without forcing
\(S_i+E_i+I_i+R_i+V_i=1\). The independent state equations are

\[
\dot S_i=\Lambda-\beta_iS_iI_i-\mu_SS_i-\nu_iS_i,
\]
\[
\dot E_i=\beta_iS_iI_i-(\alpha_E+\mu_E)E_i,
\]
\[
\dot I_i=\alpha_EE_i-(\gamma_I+\mu_I)I_i,
\]
\[
\dot R_i=\gamma_II_i-\mu_RR_i,\qquad
\dot V_i=\nu_iS_i-\mu_VV_i.
\]

TensorFlow autodifferentiation computes all time derivatives. There is no
validation split. Only configured training weeks enter I/V and weak S/E/R
prior losses. Physics and forecast-shape constraints may cover the forecast
domain but do not read future I labels. The saved forecast is the direct
neural-network output; no numerical ODE continuation is used.

All rates in `config.py` use weeks. The original fixed values
\(\alpha_E=0.238\times7\) and \(\gamma_I=0.100\times7\) are unchanged.
Recruitment and removal constants are fixed, not learned; their annual source
values and conversions are listed in `parameter_sources.csv`. SEIRV and
SEIRV-WN use the same causal, no-migration S/E/R weak-prior table so that their
comparison changes only the migration mechanism.
