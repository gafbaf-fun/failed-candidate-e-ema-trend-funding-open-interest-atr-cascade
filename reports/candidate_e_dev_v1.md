# Candidate E Development Study Report (v1)

> **Verdict:** **`REJECT_IN_DEVELOPMENT`** (0/18 non-stress policies passed all 9 gates)
> **Development Window:** `2022-01-31` – `2023-12-29` (482 NYSE sessions)
> **Holdout Firewall:** `2024-01-01+` strictly sealed and untouched.
> **Study Artifact Dir:** `results/candidate_e_v1`

## 1. Contest Table (20 Frozen Policies + Controls & Like-for-Like Placebos)

*Note: `Trades` reports `n_base_campaigns` (distinct base campaigns; `SPY` displays `0` where N/A). All 30 crypto runs recorded `0` missing funding slots and `0` missing funding marks.*

| Policy | Equity | Total Ret | CAGR | MaxDD | Sharpe | Calmar | Trades | OvAct | Fee+Slip/Gross | Top5 Camp | Rand Pct | 2022 | 2023 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `e_ovA1_haircut__slps` | $117,133 | 17.13% | 8.64% | -25.68% | 0.47 | 0.34 | 66 | 7 | 15.1% | 74.7% | 83.0% | -19.5% | 45.5% |
| `e_ovA2_gate__slps` | $118,088 | 18.09% | 9.10% | -26.45% | 0.48 | 0.34 | 64 | 7 | 14.7% | 75.0% | 84.0% | -20.3% | 48.2% |
| `e_ovA1_haircut__long_spot` | $115,865 | 15.87% | 8.02% | -21.34% | 0.50 | 0.38 | 35 | 6 | 9.1% | 88.0% | 65.5% | -21.0% | 46.7% |
| `e_ovB1_lock_k20__slps` | $121,284 | 21.28% | 10.64% | -24.38% | 0.54 | 0.44 | 63 | 3 | 12.9% | 74.6% | 87.5% | -18.1% | 48.1% |
| `e_ovB1_lock_k25__slps` | $123,082 | 23.08% | 11.50% | -24.38% | 0.57 | 0.47 | 62 | 3 | 11.8% | 74.6% | 88.0% | -18.1% | 50.3% |
| `e_ovB2_staged_k20__slps` | $118,010 | 18.01% | 9.07% | -22.22% | 0.48 | 0.41 | 88 | 56 | 17.3% | 64.4% | 84.0% | -20.5% | 48.5% |
| `e_ovB2_staged_k20__long_spot` | $124,573 | 24.57% | 12.20% | -20.41% | 0.65 | 0.60 | 47 | 56 | 7.3% | 87.3% | 83.0% | -19.7% | 55.1% |
| `e_ovC1_tighten_twoplus__slps` | $90,665 | -9.33% | -5.01% | -17.54% | -0.82 | -0.29 | 51 | 77 | — | 53.7% | 59.0% | -16.4% | 8.5% |
| `e_ovC2_exit_twoplus__slps` | $88,132 | -11.87% | -6.41% | -15.73% | -1.22 | -0.41 | 52 | 44 | — | 61.9% | 54.0% | -14.9% | 3.6% |
| `e_ovC3_exit_flowcross__slps` | $106,460 | 6.46% | 3.33% | -16.79% | 0.33 | 0.20 | 57 | 31 | 31.4% | 60.2% | 72.5% | -15.0% | 25.2% |
| `e_ovC1_tighten_twoplus__long_spot` | $93,728 | -6.27% | -3.34% | -12.50% | -0.80 | -0.27 | 26 | 37 | — | 82.6% | 16.5% | -12.1% | 6.7% |
| `e_ovD1_tp20_nobe__slps` | $107,591 | 7.59% | 3.91% | -25.19% | 0.29 | 0.16 | 66 | 10 | 31.0% | 67.3% | 73.5% | -22.3% | 38.5% |
| `e_ovD2_tp20_be__slps` | $107,591 | 7.59% | 3.91% | -25.19% | 0.29 | 0.16 | 66 | 10 | 31.0% | 67.3% | 73.5% | -22.3% | 38.5% |
| `e_ovD3_tp15_nobe__slps` | $104,283 | 4.28% | 2.22% | -24.34% | 0.21 | 0.09 | 66 | 13 | 47.9% | 63.5% | 71.5% | -21.8% | 33.3% |
| `e_ovD4_tp15_be__slps` | $104,283 | 4.28% | 2.22% | -24.34% | 0.21 | 0.09 | 66 | 13 | 47.9% | 63.5% | 71.5% | -21.8% | 33.3% |
| `e_ovD5_runner30__slps` | $114,538 | 14.54% | 7.37% | -27.07% | 0.41 | 0.27 | 67 | 4 | 18.6% | 74.0% | 81.0% | -20.2% | 43.5% |
| `e_combo_AB__slps` | $118,950 | 18.95% | 9.52% | -24.27% | 0.51 | 0.39 | 63 | 9 | 13.5% | 74.6% | 85.5% | -18.0% | 45.0% |
| `e_combo_ABC__slps` | $88,672 | -11.33% | -6.11% | -17.95% | -1.05 | -0.34 | 50 | 81 | — | 52.9% | 55.0% | -16.9% | 6.6% |
| `e_combo_ABC__slps__friction_2x` | $86,653 | -13.35% | -7.23% | -18.80% | -1.26 | -0.38 | 50 | 81 | — | 54.7% | 50.5% | -17.8% | 5.4% |
| `e_combo_ABC__slps__delay_1h` | $90,127 | -9.87% | -5.30% | -16.91% | -0.95 | -0.31 | 50 | 80 | — | 52.7% | 58.0% | -15.8% | 7.0% |
| `spy_buy_hold` | $109,008 | 9.01% | 4.62% | -22.09% | 0.33 | 0.21 | 0 | — | — | — | — | -13.6% | 26.2% |
| `passive_btc_eth` | $97,403 | -2.50% | -1.32% | -67.35% | 0.28 | -0.02 | 0 | 0 | — | 100.0% | — | -56.1% | 122.3% |
| `htf_trend_only__slps` | $119,513 | 19.51% | 9.79% | -25.78% | 0.50 | 0.38 | 66 | 0 | 14.3% | 74.7% | — | -19.6% | 48.7% |
| `htf_trend_only__long_spot` | $117,610 | 17.61% | 8.87% | -21.84% | 0.51 | 0.41 | 35 | 0 | 9.1% | 88.6% | — | -21.5% | 49.8% |
| `matched_random_htf__slps` | $78,646 | -21.35% | -11.83% | -28.34% | -0.68 | -0.42 | 66 | 0 | — | 64.8% | — | -2.7% | -19.1% |
| `matched_random_htf__long_spot` | $80,675 | -19.32% | -10.64% | -25.18% | -0.59 | -0.42 | 35 | 0 | — | 79.0% | — | -18.9% | -0.6% |
| `overlay_c_placebo_C1__slps` | $157,285 | 57.29% | 26.79% | -9.83% | 1.70 | 2.72 | 54 | 77 | 5.2% | 60.5% | — | -0.4% | 58.0% |
| `overlay_c_placebo_C2__slps` | $168,872 | 68.87% | 31.60% | -12.27% | 1.81 | 2.58 | 53 | 44 | 4.2% | 68.4% | — | -1.9% | 72.2% |
| `overlay_c_placebo_C3__slps` | $172,476 | 72.48% | 33.06% | -11.11% | 1.50 | 2.98 | 59 | 31 | 4.7% | 67.7% | — | 4.5% | 65.0% |
| `overlay_c_placebo_C1__long_spot` | $148,762 | 48.76% | 23.14% | -6.09% | 1.55 | 3.80 | 27 | 37 | 3.3% | 78.0% | — | -2.8% | 53.0% |
| `overlay_c_placebo_ABC__slps` | $155,874 | 55.87% | 26.19% | -8.24% | 1.76 | 3.18 | 51 | 82 | 4.8% | 58.0% | — | 1.0% | 54.4% |

### Multi-Seed Arm-Matched Random Null Distributions

| Arm | Seeds | Min Ret | Median Ret | P90 Ret | Max Ret | Mean Drawn | Min Drawn |
|---|---:|---:|---:|---:|---:|---:|---:|
| `long_spot` | 200 | -24.00% | 8.59% | 30.76% | 51.01% | 100.0% | 100.0% |
| `spot_long_perp_short` | 200 | -66.86% | -13.44% | 30.18% | 100.35% | 100.0% | 100.0% |

## 2. Ablation Deltas & Paired Bootstrap Transparency (Gates 2 & 4)

| Policy | Base Anchor | Δ Ret (pp) | Δ MaxDD (pp) | Δ SR | vs SPY WR CI | vs SPY Holm p (>) | vs Base WR CI | vs Base Holm p (>) | UTC p (2s) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|
| `e_ovA1_haircut__slps` | `htf_trend_only__slps` | -2.38 | 0.10 | -0.03 | [0.484, 2.489] | 1.0000 | [0.880, 1.062] | 1.0000 | 0.6485 |
| `e_ovA2_gate__slps` | `htf_trend_only__slps` | -1.42 | -0.66 | -0.03 | [0.477, 2.599] | 1.0000 | [0.966, 1.006] | 1.0000 | 0.4249 |
| `e_ovA1_haircut__long_spot` | `htf_trend_only__long_spot` | -1.74 | 0.50 | -0.01 | [0.561, 2.087] | 1.0000 | [0.886, 1.065] | 1.0000 | 0.7199 |
| `e_ovB1_lock_k20__slps` | `htf_trend_only__slps` | 1.77 | 1.41 | 0.03 | [0.488, 2.665] | 1.0000 | [0.984, 1.060] | 1.0000 | 0.4663 |
| `e_ovB1_lock_k25__slps` | `htf_trend_only__slps` | 3.57 | 1.41 | 0.07 | [0.494, 2.710] | 1.0000 | [0.991, 1.086] | 1.0000 | 0.1892 |
| `e_ovB2_staged_k20__slps` | `htf_trend_only__slps` | -1.50 | 3.56 | -0.02 | [0.486, 2.533] | 1.0000 | [0.748, 1.277] | 1.0000 | 0.9206 |
| `e_ovB2_staged_k20__long_spot` | `htf_trend_only__long_spot` | 6.96 | 1.43 | 0.14 | [0.589, 2.373] | 1.0000 | [0.934, 1.199] | 1.0000 | 0.3737 |
| `e_ovC1_tighten_twoplus__slps` | `htf_trend_only__slps` | -28.85 | 8.25 | -1.32 | [0.504, 1.359] | 1.0000 | [0.393, 1.380] | 1.0000 | 0.3627 |
| `e_ovC2_exit_twoplus__slps` | `htf_trend_only__slps` | -31.38 | 10.05 | -1.72 | [0.489, 1.324] | 1.0000 | [0.374, 1.367] | 1.0000 | 0.3267 |
| `e_ovC3_exit_flowcross__slps` | `htf_trend_only__slps` | -13.05 | 8.99 | -0.17 | [0.545, 1.791] | 1.0000 | [0.564, 1.364] | 1.0000 | 0.5799 |
| `e_ovC1_tighten_twoplus__long_spot` | `htf_trend_only__long_spot` | -23.88 | 9.34 | -1.31 | [0.525, 1.385] | 1.0000 | [0.434, 1.320] | 1.0000 | 0.3779 |
| `e_ovD1_tp20_nobe__slps` | `htf_trend_only__slps` | -11.92 | 0.60 | -0.22 | [0.467, 2.152] | 1.0000 | [0.769, 1.033] | 1.0000 | 0.1398 |
| `e_ovD2_tp20_be__slps` | `htf_trend_only__slps` | -11.92 | 0.60 | -0.22 | [0.467, 2.152] | 1.0000 | [0.769, 1.033] | 1.0000 | 0.1398 |
| `e_ovD3_tp15_nobe__slps` | `htf_trend_only__slps` | -15.23 | 1.44 | -0.29 | [0.466, 2.008] | 1.0000 | [0.710, 1.043] | 1.0000 | 0.1406 |
| `e_ovD4_tp15_be__slps` | `htf_trend_only__slps` | -15.23 | 1.44 | -0.29 | [0.466, 2.008] | 1.0000 | [0.710, 1.043] | 1.0000 | 0.1406 |
| `e_ovD5_runner30__slps` | `htf_trend_only__slps` | -4.97 | -1.28 | -0.09 | [0.466, 2.511] | 1.0000 | [0.909, 1.005] | 1.0000 | 0.1008 |
| `e_combo_AB__slps` | `htf_trend_only__slps` | -0.56 | 1.51 | 0.01 | [0.489, 2.545] | 1.0000 | [0.890, 1.096] | 1.0000 | 0.8972 |
| `e_combo_ABC__slps` | `htf_trend_only__slps` | -30.84 | 7.83 | -1.56 | [0.491, 1.330] | 1.0000 | [0.380, 1.356] | 1.0000 | 0.3235 |

## 3. Overlay D `no_be` vs. `be_stop` Head-to-Head Ablation

| Comparison | Ann Log Diff | Total Return Gap (pp) | Wealth Ratio | p-value (2s) |
|---|---:|---:|---:|---:|
| `D2 (TP 2.0R, BE)` vs `D1 (TP 2.0R, no BE)` | 0.0000 | 0.00 | 1.000 | — |
| `D4 (TP 1.5R, BE)` vs `D3 (TP 1.5R, no BE)` | 0.0000 | 0.00 | 1.000 | — |

## 4. 4-Fold Purged Walk-Forward Stability Audit

- **Mode:** `canonical_2022_2023` · **Purge/Embargo:** `7` calendar days (min realized gap: `7.0` days)
- **Concatenated OOS:** Return `-9.09%`, Sharpe `-0.27`, MaxDD `-23.96%`, Excess vs Base SLPS `-25.61 pp`, Excess vs SPY `-27.26 pp`

| Fold | Train Window | OOS Window | Purge (d) | Selected Policy | IS SR | OOS SR | OOS Ret |
|---|---|---|---:|---|---:|---:|---:|
| `F2` | `2022-02-01..2022-07-25` | `2022-08-01..2023-01-31` | 7.0 | `e_ovA1_haircut__slps` | 0.30 | -0.34 | -5.19% |
| `F3` | `2022-02-01..2023-01-25` | `2023-02-01..2023-07-31` | 7.0 | `e_ovB2_staged_k20__long_spot` | 0.30 | -0.49 | -5.50% |
| `F4` | `2022-02-01..2023-07-25` | `2023-08-01..2023-12-29` | 7.0 | `e_ovC3_exit_flowcross__slps` | 0.33 | 0.45 | 1.47% |

## 5. Overfitting Gates (CSCV PBO & DSR)

*Note: `d_stats.compute_cscv_pbo` deduplicates bit-identical columns (`D2 == D1` and `D4 == D3`), evaluating CSCV across `18` / `16` / `65` unique columns respectively.*

| Scope | N Trials | Non-Deg Disp Cols | CSCV PBO (SR) | CSCV PBO (LogG) | Top Policy | Top DSR(N) | Top DSR(100) |
|---|---:|---:|---:|---:|---|---:|---:|
| Within Candidate E (all) | 20 | 20 | 74.3% | 80.0% | `e_ovB2_staged_k20__long_spot` | 17.5% | 6.1% |
| Non-Stress Only | 18 | 18 | 77.1% | 82.9% | `e_ovB2_staged_k20__long_spot` | 24.7% | 10.2% |
| Cross-Program (D v1+v2 + E) | 68 | 67 | 42.9% | 75.7% | `e_ovB2_staged_k20__long_spot` | 0.1% | 0.0% |

## 6. Automated 9-Gate Promotion Scorecard

| Policy | G1 | G2 | G3 | G4 | G5 | G6 | G7 | G8 | G9 | Verdict | F2–F4 SR | Notes |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|---:|---|
| `e_ovA1_haircut__slps` | FAIL | PASS | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.52 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovA2_gate__slps` | FAIL | PASS | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.53 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovA1_haircut__long_spot` | FAIL | PASS | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.79 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovB1_lock_k20__slps` | FAIL | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.59 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovB1_lock_k25__slps` | FAIL | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.64 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovB2_staged_k20__slps` | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | **FAIL** | 0.63 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovB2_staged_k20__long_spot` | PASS | PASS | PASS | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.98 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovC1_tighten_twoplus__slps` | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.08 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovC2_exit_twoplus__slps` | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | -0.55 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovC3_exit_flowcross__slps` | PASS | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | **FAIL** | 0.71 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovC1_tighten_twoplus__long_spot` | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | -0.03 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovD1_tp20_nobe__slps` | PASS | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.37 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovD2_tp20_be__slps` | PASS | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.37 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovD3_tp15_nobe__slps` | PASS | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.29 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovD4_tp15_be__slps` | PASS | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.29 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_ovD5_runner30__slps` | FAIL | PASS | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.45 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_combo_AB__slps` | FAIL | PASS | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | 0.57 | cross_program_dsr_100_below_0_85, no_stress_evidence |
| `e_combo_ABC__slps` | PASS | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **FAIL** | -0.15 | cross_program_dsr_100_below_0_85, failed_stress_or_fee_headroom |

*Gate structure notes: `policies_passing_gates_1_7_9_needing_dedicated_stress = []` (zero policies in `#1–#17` cleared Gates 1–7 & 9 even setting Gate 8 aside). Gate 8 fails by construction (`no_stress_evidence`) for `#1–#17`; Gate 7 fails for all 18 because every policy lost money in 2022 (making 2023 `100%` of positive log return, `single_year_dominated == True`) and the global 4-fold purged walk-forward OOS Sharpe is `-0.27`. Crucially, Gates 5 (`CSCV PBO = 74.3%–82.9%` within-E, `42.9%–75.7%` cross-program) and 6 (`within-E DSR(100) <= 10.2%`, `cross-program DSR(100) <= 0.03%`) fail independently for every single policy.*

---

## 7. Quarterly Regime Stability (`2022` Bear vs. `2023` Bull)

| Policy / Control | 2022-Q1 | 2022-Q2 | 2022-Q3 | 2022-Q4 | 2023-Q1 | 2023-Q2 | 2023-Q3 | 2023-Q4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `htf_trend_only__slps` | -12.5% | +21.9% | -10.0% | -16.2% | +26.4% | -8.2% | +3.2% | +24.1% |
| `htf_trend_only__long_spot` | -3.0% | -2.6% | -6.7% | -11.0% | +28.8% | -4.3% | -2.6% | +24.8% |
| `e_ovB1_lock_k25__slps` | -12.5% | +21.9% | -8.3% | -16.2% | +26.4% | -7.2% | +3.2% | +24.1% |
| `e_ovB2_staged_k20__long_spot` | -2.7% | -7.0% | -2.3% | -9.2% | +31.5% | -3.9% | -4.1% | +28.0% |
| `e_ovA2_gate__slps` | -12.5% | +21.9% | -10.8% | -16.2% | +26.5% | -8.8% | +3.2% | +24.5% |
| `e_ovC3_exit_flowcross__slps` | -9.2% | +7.3% | -6.4% | -6.7% | +22.7% | +0.8% | +1.9% | -0.7% |
| `e_ovD1_tp20_nobe__slps` | -12.5% | +16.9% | -9.3% | -16.2% | +21.7% | -7.3% | +4.5% | +17.5% |
| `e_ovD5_runner30__slps` | -12.5% | +21.9% | -10.7% | -16.2% | +26.4% | -8.2% | +3.3% | +19.7% |
| `e_combo_AB__slps` | -12.5% | +21.9% | -8.3% | -16.1% | +22.3% | -7.9% | +3.2% | +24.8% |
| `e_combo_ABC__slps` | -7.2% | -0.1% | -6.4% | -4.2% | +7.6% | -1.1% | -1.0% | +1.1% |
| **SPY Buy & Hold (DRIP)** | **+0.7%** | **-16.1%** | **-4.9%** | **+7.6%** | **+7.5%** | **+8.7%** | **-3.2%** | **+11.6%** |
| `passive_btc_eth` (50/50 spot) | +20.4% | -63.8% | +15.1% | -12.7% | +62.1% | +6.0% | -12.4% | +47.7% |

---

## 8. Forensic Synthesis, Methodological Disclosures & Scientific Closeout

### 8.1 Verdict by Tier 2 Hypothesis

1. **HTF `12H` Horizon Shift (Confirmed Structural Improvement over Candidate D):** Moving from 30m standalone entries (`671–1,227` trades, `-41.7%` to `-83.3%` in Candidate D v2) to a clean `12H` EMA trend anchor with `2.5 ATR` trailing stops (`htf_trend_only__slps`: `+19.51%`, Sharpe `0.50`, `66` campaigns, fee+slip `14.3%` of gross; `htf_trend_only__long_spot`: `+17.61%`, Sharpe `0.51`, `35` campaigns, fee+slip `9.1%` of gross) eliminated the fee-bleed death spiral and beat `SPY` (`+9.01%`), `passive_btc_eth` (`-2.50%`, `-67.4%` MaxDD), and 200-seed arm-matched random nulls (`SLPS` median `-13.44%`, `long_spot` median `+8.59%`). However, base trend-following still suffered `-19.6%` to `-21.5%` bear-chop losses in 2022 (`2022-Q1 / Q3 / Q4`).
2. **Overlay A — Funding-Time Deformation & OI Flush (`01.08`, `02.05`, `06.04`): INCONCLUSIVE (Under-Powered; Negative Point Estimate).** All three variants (`A1` haircut, `A2` gate, `long_spot`) triggered only `6–7` distinct activations (`< 10` Gate 1 floor, therefore formally **inconclusive** under pre-registration) and posted slightly negative point deltas vs. base (`-1.42` to `-2.38 pp`, `vs Base UTC 2s p = 0.42–0.72`).
3. **Overlay B — Vol-Normalized ATR Cascade Lock & Staged Re-Entry (`02.08`, `02.09`, `04.12`): B1 INCONCLUSIVE; B2 MODEST POINT LIFT, NOT PROMOTABLE.** `B1` (`k2=2.0` / `2.5`) added `+1.77` to `+3.57 pp` (`+21.28%` / `+23.08%`, Sharpe `0.54–0.57`) but fired only `3` distinct cascade lock episodes (`< 10` Gate 1 floor -> formally **inconclusive**). `B2` staged `long_spot` (`56` activations) achieved the study's highest point return (`+24.57%`, `+6.96 pp` vs. `long_spot` base, Sharpe `0.65`, Lo-2002 Sharpe `0.66`, `acf1 = -0.008`, `skew = +1.11`, `kurt = 15.88`, MaxDD `-20.41%`, `F2–F4 OOS SR = 0.98`), **but** paired block bootstrap vs. base was statistically indistinguishable from zero (`vs Base WR CI [0.934, 1.199]`, `Holm p = 1.00`, `UTC 2s p = 0.37`), top-5 campaign concentration reached `87.3%` (`> 65%` Gate 9 limit), `2022` return remained `-19.7%` (worse than SPY `-13.6%`), and overfitting gates failed decisively (`within-E CSCV PBO = 74.3%–80.0%`, `within-E DSR(100) = 6.1%`, `cross-program DSR(68) = 0.06%`, `DSR(100) = 0.03%`).
4. **Overlay C — `d_v2` Order-Flow Reversal Early-Exit Override (`02.04`, `03.07`): REJECTED.** Repurposing `events_v2` opposing multi-group flow as an early-exit/tightening override (`31–81` activations) dragged net return by **`-13.05` to `-31.38 pp`** relative to `htf_trend_only` (`C1 -9.33%`, `C2 -11.87%`, `C3 +6.46%`, `ABC -11.33%`), with negative Sharpe on `C1`, `C2`, and `ABC`. Truncating multi-week right-skewed crypto trends early on opposing 30m flow spikes cut off the `2023-Q1` & `2023-Q4` right tail that pays for bear-market chop.
5. **Overlay D — `f = 1/(1+R)` Partials (`D1–D4`) & `30%` Macro Short Runner (`D5`) (`01.06`, `03.02`, `04.04`, `04.05`): D1–D4 NOT SUPPORTED; D5 INCONCLUSIVE.** Taking partial profits at `2.0R` (`10` partials, `-11.92 pp`, `$107,591`) or `1.5R` (`13` partials, `-15.23 pp`, `$104,283`) reduced point terminal wealth and Sharpe (`0.21–0.29` vs. `0.50`) relative to full trailing exits, though paired-bootstrap wealth-ratio CIs still straddle `1.0` (`[0.710, 1.043]`, `UTC 2s p = 0.14` -> formally **not supported**). The `30%` late-bear macro short runner (`D5`) triggered only `4` times (`< 10` Gate 1 floor -> formally **inconclusive**), with a `-4.97 pp` point drag (`+14.54%`) and slightly worse MaxDD (`-27.07%` vs. `-25.78%`).

### 8.2 Mandatory Methodological Disclosures (Data & Accounting Audit)

1. **Overlay C Placebo Ex-Post Clairvoyance Artifact (Invalid Gate 4 Control; Zero Leakage Into Policies):** The five pinned `overlay_c_placebo_*` controls in Section 1 printed anomalously high returns (`+48.8%` to `+72.5%`, Sharpe `1.50–1.81`). Independent forensic audit confirmed this is a **control-only sampling artifact**, making the pinned per-campaign placebo **invalid as a Gate 4 control**: sampling an exit time inside a campaign's *future realized lifetime* (`[entry_ms + 12h, exit_ms)`, and `[entry_ms + 12h, exit_ms - 24h)` on `> 36h` campaigns via `slots_s2_ready` in `e_sim.py`) introduces end-of-trade clairvoyance—exiting losing stops early while holding long-lived winners before their final trailing-stop giveback. **Zero** placebo data leaks into any of the 20 Candidate E policies (`#1–#20` execute before placebos are constructed and placebos are excluded from PBO/DSR trial matrices). Against an independent strictly causal constant-hazard random trigger null matching empirical per-30m-slot `events_v2` `two_plus` rates (`BTC 0.54% long / 1.29% short`; `ETH 0.90% long / 1.24% short`, 100-seed audit): `C1` (`-9.33%`) and `C2` (`-11.87%`) trailed the causal null medians (`-4.28%`, 9th pct; `-7.29%`, 7th pct), while `C3` (`+6.46%`) ranked at the 75th percentile of its causal null (`-1.26%`) yet **still failed Gate 4 cleanly against the base anchor alone** (`-13.05 pp` vs. `htf_trend_only__slps` `+19.51%`, lower Sharpe `0.33` vs. `0.50`, and below SPY `+9.01%`). No Gate verdict is affected.
2. **Overlay D `no_be` vs. `be_stop` Exact Identity (`D2 == D1`, `D4 == D3`, `0` BE Stops):** Verified not to be a simulator bug (an injected adverse intrabar test fired `be_stop` in 3/3 checks). On `4` of `10` D2 fills and `5` of `13` D4 fills, the `12H` close-confirmed `2.5 ATR` trailing stop was still below entry when TP1 triggered intrabar; `0` BE stops fired simply because price never retraced back to breakeven after TP1 before the runner exited (closest approach `0.05 ATR`). This is an outcome of this `10` / `13`-fill development sample, not a structural redundancy.
3. **Zero Missing Funding Slots / Spot-Fallback Marks (`M8`):** Across all 30 crypto runs (20 policies + 10 crypto controls/placebos; SPY has no funding fields), `total_missing_funding_slots == 0` and `total_missing_funding_marks == 0`, with `0–10` verified Binance spot 5m fallback marks used on the 3–4 excluded perp reconciliation days (`2022-05-01` ETH, `2022-06-23`, `2022-07-04`, `2023-11-14`) and `0–2` stale NYSE equity marks on excluded/outage dates (`2023-03-24`, etc.). Multi-seed arm-matched random nulls (`200` seeds/arm) achieved `100.0%` placement fidelity (`mean_drawn_ratio = min_drawn_ratio = 1.000`).

### 8.3 Formal Closeout & Provenance

- **Decision:** **REJECT Candidate E in development (`0 / 18` policies passed; `CSCV PBO = 42.9%–82.9%`, `cross-program DSR(100) <= 0.03%`, `4-fold purged WF OOS = -9.09%`, Sharpe `-0.27`).**
- **Holdout Preservation:** The `2024-01-01` onward holdout benchmark remains **100% sealed and untouched** (`allow_eval: false`, verified in `manifest.json`).
- **Registry:** [candidate_e_htf_overlay_registry.md](../docs/candidate_e_htf_overlay_registry.md) (`SHA-256: 6d677e59...`)
- **Pinned Study Outputs:** [2021-12-01-2023-12-31-1797882332319](../results/candidate_e_v1)

