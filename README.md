# SEIRV-WN / SEIRV Independent Training Version

This directory reorganizes the original project so that the two models train independently while still using one
Notebook for centralized control of switches, time ranges, epochs, and loss weights.

## Structure

- `seirv_wn_pinn/`: contains only SEIRV-WN. The model always uses the nine-region commuting network and learns
  time-varying \(\beta_i(t)\) and \(m_i(t)\), while adding migration terms to the five-compartment physics residual.
  The beta network also receives an explicit reference constraint from the beta-formula curve generated before training;
  beta reconstructed from the current S/E states after training is used only for diagnosis and is not included in the loss.
- `seirv_pinn/`: contains only network-free SEIRV. The core model, configuration, and training loop contain no commuting
  matrices, migration parameters, or migration loss.
- `notebooks/01_separate_seirv_wn_vs_seirv.ipynb`: the only centralized control entry point.
- `ode_baselines/`: ODE-SEIR and ODE-SIR baselines over the same weeks 1--21 range.
- `compare_four_models.py`: performs a unified comparison of SEIRV-WN, SEIRV, ODE-SEIR, and ODE-SIR.
- `compare_runs.py`: checks whether two completed experiments are comparable, then combines metrics, rankings, and figures;
  it does not participate in model training.

Both models directly map time to SEIRV states. The forecast interval is evaluated once by the neural network,
without continuation by an ODE integrator. The code does not split a validation set, and I labels from test weeks do not
enter the training loss; they are used only to generate test metrics after training is complete.

Both PINNs use the complete local equations containing \(\Lambda\), \(\mu_S\), \(\mu_E\), \(\mu_I\),
\(\mu_R\), and \(\mu_V\). The original
\(\alpha_E=0.238\times7\) and \(\gamma_I=0.100\times7\) are unchanged, as are the network layers,
learning rate, epochs, m range, and all loss weights. Only the SEIRV-WN beta upper bound is expanded from 4
to 12 to accommodate the fixed reference curve; the beta ranges for ODE-SEIR, ODE-SIR, and ordinary SEIRV
remain unchanged. The added demographic constants are converted from annual values to fixed weekly constants,
are not learned, and their sources and conversions are documented in `parameter_sources.csv`.

The new `latent_compartment_priors_full_equations_no_migration.csv` retains the original I
MA(4) proxy and V data; E is causally back-calculated from the complete I equation, while S/R are generated week by week
from the original week-1 anchor using the complete local equations. The weak-prior generation stage does not use migration,
apply extra smoothing, or enforce that the five compartments sum to 1. Formal SEIRV-WN training still uses LODES migration
and time-varying \(m_i(t)\) shared across the five compartments within each region.

The fixed beta reference curve is stored separately in
`seirv_wn_pinn/data/processed/beta_reference_from_SE_data_no_migration.csv`.
It is computed once before training from fixed S/E/I/V data using the original no-migration S and E equations.
It serves only as a soft reference during SEIRV-WN beta-network training and is not passed to ODE or ordinary SEIRV.

## Data and Commuting Network

The I proxy, vaccination, and model-prior data are copied separately into the two projects to avoid sharing training inputs
across directories at runtime. The 2021, 2022, and 2023 SEIRV-WN commuting matrices are built from the U.S. Census LEHD LODES 8
`od_aux_JT01` primary-workplace data: rows represent the residence state and columns represent the work state. Raw directed
commuter counts are first divided by the population of the residence state, then averaged with the reverse flow to satisfy
the current symmetric diffusion operator, and finally normalized so that the mean row sum is 1.

- Data homepage: https://lehd.ces.census.gov/data/
- LODES 8 technical documentation: https://lehd.ces.census.gov/data/lodes/LODES8/LODESTechDoc8.3.pdf

The season mapping is: `2021-22 -> 2021`, `2022-23 -> 2022`, and `2023-24 -> 2023`.
The generated 9×9 matrices are located at `seirv_wn_pinn/data/processed/commuting_flows_*.csv`,
and the raw compressed data are stored in `seirv_wn_pinn/data/lodes_raw/`.

## Windows Usage

Python 3.11 is recommended:

```powershell
cd C:\Users\dell\Desktop\SEIRV-WN-clean
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

Open `notebooks/01_separate_seirv_wn_vs_seirv.ipynb` and first modify the two parameter cells:

- `RUN_SEIRV_WN` / `RUN_SEIRV` / `RUN_ODE_BASELINES`: control whether each model is trained.
- `WN_*`: controls SEIRV-WN only.
- `SEIRV_*`: controls SEIRV only.
- `*_START_WEEK`, `*_TRAIN_END_WEEK`, and `*_END_WEEK`: control the data start,
  training end, and forecast end weeks, respectively.
- `*_PRETRAIN_EPOCHS` and `*_JOINT_EPOCHS`: formal training epochs.
- `*_QUICK=True`: uses quick epochs only to check whether the code runs successfully.
- `WN_WEIGHT_BETA_FORMULA`: controls how strongly the beta network follows the fixed beta-formula reference curve;
  the default value `0.10` is recommended as a starting point.

For a fair comparison, the season, time range, and seeds must be identical for both models. The final
Notebook cell enforces these checks before combining metrics.

The Notebook can also be bypassed by running:

```powershell
.\.venv\Scripts\python.exe -m seirv_wn_pinn.run_seirv_wn --seeds 2026
.\.venv\Scripts\python.exe -m seirv_pinn.run_seirv --seeds 2026
```

## Outputs

The following files are saved for each random seed:

- `weekly_outputs.csv`: direct PINN states, I predictions, beta, and other quantities for all weeks.
- `beta_fixed_prior_summary.csv`: the difference between the beta network and the fixed beta-formula reference curve during training.
- `beta_dynamic_equation_summary.csv`: dynamic-equation beta reconstructed from the current network states after training;
  it is used only for diagnosis and is not included in the training loss.
- `test_metrics_by_state.csv`: test MAE, RMSE, Bias, and R² calculated only after training is complete.
- `metrics_training_and_forecast.csv`: MAE, RMSE, NRMSE, MAPE, Bias, and R² for the training and forecast segments;
  the nine-region values and the equally weighted macro average are stored in the same CSV.
- `histories/training_history.csv`: training-objective history.
- `weights/model.weights.h5`: model weights selected by the training objective.
- `run_settings.json` and `quality_checks.json`: complete parameter settings and forecast-path declarations.

The `regions/region_code/` directory in each model run directory stores separate PNG and PDF files for each region.
Training scatter points are navy and test scatter points are green; SEIRV-WN uses a red solid line, while SEIRV uses an orange
dash-dot line. Figure labels and font sizes can be modified directly in `PLOT_LABELS` and `PLOT_FONT_SIZES` at the top of the two
`reporting.py` files. The four-model figures in the Notebook are similarly controlled by `PLOT_CONFIG` in the final plotting cell.
The standalone beta and m figures do not display a grid; the fixed beta-formula reference line is blue and is plotted only during training.

The default weights for slope, curvature, tail, and forecast-shape losses remain in the two packages' `config.py` files;
the Notebook no longer redefines the slope or forecast-extrapolation weights.

SEIRV-WN additionally saves `migration_weekly.csv`, `m.png`, `migration_I.png`, and `beta.png`, which displays
the beta network together with the fixed-formula reference. The comparison directory contains merged forecasts, state-level/seed-level test
metrics, average test RMSE rankings, and nine-region overlay figures.

This version no longer contains a separate weeks 1--52 beta/m learning module. The design provides the WN model with real and auditable
spatial information, but it cannot honestly guarantee before training that it will outperform SEIRV. The final judgment should be based on
post-training test metrics across multiple identical random seeds and on the migration contribution.
