# SEIRV-WN mathematical specification

This package trains only the network-coupled model. It has no flag that can
turn it into SEIRV. The direct neural network maps time to five compartments,
state-specific transmission, and state-specific migration intensity:

\[
t\mapsto(S_i,E_i,I_i,R_i,V_i),\qquad
t\mapsto\beta_i(t),\qquad t\mapsto m_i(t).
\]

Independent sigmoid outputs enforce non-negativity without forcing
\(S_i+E_i+I_i+R_i+V_i=1\). For every compartment \(X\), the LODES commuting
network contributes

\[
\mathcal M_{X,i}=\sum_j w_{ij}\sqrt{m_i(t)m_j(t)}(X_j-X_i).
\]

The PINN residuals are

\[
\dot S_i=\Lambda-\beta_iS_iI_i-\mu_SS_i-\nu_iS_i+\mathcal M_{S,i},
\]
\[
\dot E_i=\beta_iS_iI_i-(\alpha_E+\mu_E)E_i+\mathcal M_{E,i},
\]
\[
\dot I_i=\alpha_EE_i-(\gamma_I+\mu_I)I_i+\mathcal M_{I,i},
\]
\[
\dot R_i=\gamma_II_i-\mu_RR_i+\mathcal M_{R,i},\qquad
\dot V_i=\nu_iS_i-\mu_VV_i+\mathcal M_{V,i}.
\]

`graph.py` loads a season-specific LEHD LODES matrix. Directed commuter
counts are divided by origin population, symmetrized for the diffusion
operator, and normalized to mean row sum one. TensorFlow autodifferentiation
computes all time derivatives.

The regional beta networks are also constrained by an explicit algebraic
reconstruction of the common incidence term from the S and E equations:

\[
q_i^{(S)}=\Lambda-\mu_SS_i-\nu_iS_i+\mathcal M_{S,i}-\dot S_i,
\qquad
q_i^{(E)}=\dot E_i+(\alpha_E+\mu_E)E_i-\mathcal M_{E,i},
\]
\[
\widehat\beta_i(t)=
\frac{\{q_i^{(S)}+q_i^{(E)}\}/2}{S_iI_i}.
\]

The target is used only where the incidence and denominator are numerically
valid, is clipped to the configured beta range, and is detached before its
Huber loss is applied. Consequently the auxiliary term directly constrains
the beta network; state and migration networks remain governed by the data,
prior, and complete ODE residual losses. Both learned and formula-derived beta
values are exported for diagnosis.

All rates in `config.py` use weeks. The original fixed values
\(\alpha_E=0.238\times7\) and \(\gamma_I=0.100\times7\) are unchanged.
Recruitment and removal constants are fixed, not learned; their annual source
values and conversions are listed in `parameter_sources.csv`.

The S/E/R weak-prior table is generated causally from the existing MA(4) I
proxy and observed V coverage using the complete local equations but no
migration. Migration is introduced only in the formal WN physics residual.
The priors are never renormalised to sum to one.

There is no validation split. Only configured training weeks enter I/V and
weak S/E/R-prior losses. Physics and forecast-shape constraints may cover the
forecast domain but do not read future I labels. The saved forecast is the
direct neural-network output; no numerical ODE continuation is used.
