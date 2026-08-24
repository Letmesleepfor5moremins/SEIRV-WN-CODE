# SEIRV-WN-clean validation report

Date: 2026-08-22

## Baseline and scope

The immutable baseline was
`C:\Users\dell\Desktop\SEIRV-WN_original_before_full_equations_20260822`.
Only the two PINN packages were updated to use complete local SEIRV equations.
ODE-SIR and ODE-SEIR were not edited.

## Parameter freeze

- `ALPHA = 0.238 * 7 = 1.666 week^-1` (unchanged).
- `GAMMA = 0.100 * 7 = 0.700 week^-1` (unchanged).
- Network widths, beta/m ranges, learning rates, epoch counts, loss weights,
  forecast-shape weights, seeds and split controls are unchanged.
- All three original Notebook parameter cells are source-identical to the
  baseline Notebook.
- The new fixed annual constants are converted using `365.25 / 7` weeks/year:
  `Lambda=0.000210814510609172`, `mu_S=mu_R=mu_V=0.000173653661875428`,
  and `mu_E=mu_I=0.000196651608487337` per week.
- Sources and conversions are recorded in `parameter_sources.csv`.

## Equations and migration

The two PINNs now use the complete local S/E/I/R/V equations containing
`Lambda`, `mu_S`, `mu_E`, `mu_I`, `mu_R` and `mu_V`. Independent sigmoid
outputs replace softmax, so the compartments remain nonnegative but are not
forced to sum to one.

The original SEIRV-WN migration function is byte-identical to the baseline:

`M_i(X) = sum_j W_ij * sqrt(m_i(t) * m_j(t)) * (X_j - X_i)`.

The same learned regional `m_i(t)` is shared by S/E/I/R/V. TensorFlow tests
also verified zero migration for constant fields and conservation across the
symmetric graph.

## S/E/R weak priors

The new file is
`latent_compartment_priors_full_equations_no_migration.csv` (1404 rows: three
seasons, nine regions, 52 weeks). I remains the original MA(4) proxy and V
remains the original vaccination coverage. E is reconstructed causally from
the complete I equation; q, S and R are then generated causally from the
complete local equations and original week-1 S/R anchors.

- Migration is explicitly excluded from prior generation.
- No extra smoothing is applied to I/E/q/S/R.
- No future week is used by a previous week.
- Fractions are finite and nonnegative; they are not renormalised to sum to 1.
- The two PINN copies of the new table are byte-identical.
- Only `train_idx` rows enter S/E/R weak-prior losses; forecast rows are not
  used as labels.

## Executed checks

- 16/16 unit and TensorFlow tests passed under TensorFlow 2.21.0.
- Full RHS tensors matched independently calculated complete equations.
- The complete WN loss produced finite TensorFlow gradients.
- Eight ODE source files matched their baseline SHA-256 hashes exactly.
- Forty preserved scientific/code files (LODES raw files, commuting matrices,
  I/V inputs, anchors, training loops and graph code) had zero hash mismatch.
- The original migration method was byte-identical.
- Quick end-to-end training completed for both PINNs using the original quick
  settings (50 pretrain + 100 joint epochs), with no NaN in weekly outputs.
- Quick macro forecast RMSE was 0.002280 for SEIRV-WN and 0.002304 for SEIRV.
  These smoke results are execution checks, not formal paper results.
- Both reporting pipelines generated nine separate region folders, PNG/PDF
  figures and a combined training/forecast metrics CSV containing MAE, RMSE,
  NRMSE, MAPE, Bias and R2.

## Cleanup

Old result folders, quick-run artifacts, Notebook outputs, `__pycache__` and
the unreferenced old SEIRV prior duplicate were removed. The old WN prior was
retained because the unchanged ODE baselines still reference it. All raw and
processed LODES data were retained.
