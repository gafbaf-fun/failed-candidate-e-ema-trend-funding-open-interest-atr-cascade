# Candidate D development study registry v1 · 2026-12-17

This registry freezes the development-period execution, cost, benchmark, control, and inference specification **before** any strategy returns or benchmark comparisons are computed. Signal definitions remain unchanged from [candidate_d_registry.md](candidate_d_registry.md) (core pilot v1).

## Scope and firewall

- **Development window:** `2021-12-01` through `2023-12-31` UTC (earliest continuous common Binance history for `BTCUSDT` and `ETHUSDT` across spot 5m/30m, USD-M perpetual 5m/30m, 5m OI metrics, and 8h funding settlements; `ETHUSDT` metrics begin `2021-12-01`).
- **Warmup & active windows:** First 60 calendar days (`2,880` half-hour slots: `2021-12-01` through `2022-01-29`). The event table's first potentially eligible decision bar opens `2022-01-30 00:00 UTC` (701 calendar days through `2023-12-31`). The parallel SPY-versus-crypto portfolio contest runs over the exact common NYSE-close interval from the first post-warmup SPY NYSE close (`2022-01-31 21:00 UTC`) through the final 2023 NYSE close (`2023-12-29 21:00 UTC`, 482 NYSE sessions), so SPY and every crypto account share identical start and end instants.
- **Frozen evaluation firewall:** `2024-01-01` onward is strictly excluded in code (`end < date(2024, 1, 1)`) and must not be inspected until development criteria are met and a single frozen run is explicitly authorized.

## Execution, costs, and funding

- **Decision availability:** `model_available_ms = end_ms + 300_000` (provisional 5-minute post-close latency).
- **Entry execution:** First executable 5-minute open at `entry_ms = model_available_ms + extra_delay_ms`.
  - Base case: `extra_delay_ms = 0` (5 minutes after 30m bar close).
  - Delayed-entry stress tests: `+300_000` (+5m extra, 10m post-close) and `+1_800_000` (+30m extra, 35m post-close).
  - If the exact target 5m bar is missing or from an excluded day (failed 30m reconciliation), the trade is recorded as `missed_missing_entry` and never imputed.
- **Exit execution:** Fixed holding horizon (`24h` primary; `6h` and `72h` secondary event-study checks) at the 5m open at `entry_ms + hold_ms`. If that exact bar is missing, exit at the first observable 5m open strictly after `target_exit_ms` (flagged `delayed_exit_missing_data`). At the end of the study window, open positions are liquidated at the latest completed 5m close `<= window_end_ms` with full exit friction (`charge_terminal_liquidation = True`).
- **Transaction friction:**
  - Base: `5 bps` fee + `5 bps` half-spread/slippage per side (`10 bps` per side, `20 bps` round-trip).
  - Doubled-friction stress: `10 bps` fee + `10 bps` slippage per side (`40 bps` round-trip).
- **Perpetual funding & mark-age honesty:** Actual realized signed Binance USD-M 8-hour funding fractions applied on every scheduled 8-hour UTC slot (`00:00`, `08:00`, `16:00`) satisfying `entry_ms < slot_ms <= exit_ms`, marked at the perp close immediately preceding the slot (`slot_ms - 5m`), falling back to `slot_ms` open or the latest completed bar within `<= 10 minutes` (`max_mark_age_ms = 600_000`); older marks increment `missing_marks` and are never silently extrapolated. Missing or non-finite funding slots increment `missing_funding_slots`: in event studies and symmetric barriers they set `status = "missing_funding"` (or `"stale_funding_mark"`) with `NaN` net return; in portfolio ledgers they are tracked per trade and in `summary` (`total_missing_funding_slots`, `total_missing_funding_marks`). Equity marks at NYSE closes and daily UTC boundaries flag `stale_mark = True` whenever any open position's latest completed 5m bar is older than `1 hour` (`3_600_000 ms`). Spot positions incur zero funding.
- **Trading arms:**
  1. `long_spot`: long signals execute on Binance spot; short signals stay in cash.
  2. `spot_long_perp_short`: long signals execute on Binance spot; short signals execute on Binance USD-M perpetual with realized funding.
  3. `perp_both` (diagnostic): both long and short signals execute on Binance USD-M perpetual with realized funding.

## Portfolio mechanics and SPY alignment

- **Shared capital ledger:** `$100,000` initial USD capital across `BTCUSDT` and `ETHUSDT`, `0%` cash yield, max `1.0x` gross leverage, equal capped notionals (`50%` of current total equity per asset), max one open position per asset, no pyramiding. Simultaneous BTC and ETH triggers at the same timestamp compute total equity once and allocate pro-rata up to the leverage/cash cap.
- **Parallel primary ledgers:**
  1. `single_only`: enters on `event == True` and `bucket == "single"`.
  2. `two_plus`: enters on `event == True` and `two_plus == True` (`pair` or `triple`).
  3. `any_signal`: enters on `event == True` and `votes >= 1`.
- **SPY benchmark:** Buy-and-hold SPY over identical start and end NYSE closes (`America/New_York` DST-aware `16:00 ET` regular closes and `13:00 ET` verified NYSE early closes), using explicit cash dividend reinvestment (DRIP) cross-checked against Yahoo `Adj Close` so distributions are applied exactly once. Crypto accounts are marked causally using only completed 5m bars (`end_ms <= nyse_close_ms`) and settled funding (`slot_ms <= nyse_close_ms`).

## Prespecified experiments, controls, and falsification gates

1. **Event study (unconstrained unit notional):** 6h / 24h / 72h gross & net returns, MAE/MFE, cost & funding attribution by individual family (`flow`, `absorption`, `buildup`, `release`, `sequence`, `cross`), voting bucket (`single`, `pair`, `triple`, `two_plus`), specific group/pair/triple combinations, conflicted/neutral/unavailable accounting, delayed confirmation (immediate single vs. waiting up to 2 hours / 4 bars for `two_plus`), and symmetric 1R barrier test (`1.5%` symmetric target/stop with explicit `ambiguous` adverse stop-first resolution and `timeout` counts).
2. **Prespecified controls (identical calendar & capital):**
   - `SPY` DRIP buy-and-hold
   - `passive_btc_eth` 50/50 spot buy-and-hold (with entry and terminal liquidation costs)
   - `price_only` 48-bar sweep-and-reclaim rule (no flow, OI, or cross-asset confirmation)
   - `matched_random` entries matched to realized non-overlapping strategy trades by `(symbol, direction, ny_session, trailing_vol_tercile)` with a `24h` per-symbol non-overlap gap (`min_gap_ms = 86_400_000`) and no replacement (`allow_replacement = False`), auditing stratum relaxation via `match_diagnostics`
   - `leave_one_group_out` (`drop_flow_group`, `drop_positioning`, `drop_cross`)
3. **Inference and overfitting discipline:**
   - **Sample minimum:** De-cluster overlapping 24h events across both assets into independent joint episodes. Any primary bucket with `< 100` independent joint episodes is labeled **inconclusive** on sample size.
   - **Uncertainty:** Paired circular moving-block bootstrap (`L = 10` NYSE trading days, `5,000` replicates, seed `42`, finite-sample `(1 + k)/(B + 1)` p-value floor) for daily log-growth differences (`strategy - SPY` and `two_plus - single` on NYSE sessions, plus a secondary `two_plus - single` comparison on the continuous UTC daily 365-day calendar), with Holm-Bonferroni and Benjamini-Hochberg multiplicity adjustments preserving the full prespecified family size.
   - **Selection discipline:** Record `N = 24` tested strategy policies (9 base ledgers × arms, 9 friction/delay stresses, 6 leave-one-group-out policies) in the common NYSE-session daily return matrix for CSCV PBO (`S = 8` splits; gate `< 25%`, deduplicating bit-identical columns) and Deflated Sharpe Ratio using measured per-bar trial Sharpe dispersion (`trial_sharpes_annualized = False`) plus `DSR(100)` sensitivity (promotion reference `>= 85%`) and Lo (2002) lag-1 autocorrelation diagnostics. Passive benchmarks, price-only, and matched-random controls are tracked separately (`n_total_evaluated = 30`).
   - **Falsification rules:** If `single_only` beats `two_plus` in net terminal wealth, reject the confirmation hypothesis. If both trail SPY in net terminal wealth, reject the wealth objective regardless of win rate. Undefined diagnostics remain inconclusive.
