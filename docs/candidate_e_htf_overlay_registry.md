# Candidate E Development Registry: HTF Overlays & Regime Gates · 2026-12-20

> **Status:** FROZEN PRE-REGISTRATION v1.3 (Pre-Computation Audit Clarifications Applied — Zero Dev Returns Computed)  
> **Groundwork:** Synthesized from Tier 2 hypotheses in private research notes on a third-party BTC trading curriculum (section numbers such as `02.05` refer to those notes), explicitly engineered to avoid every empirical failure mode documented in the [Candidate D v2 closeout](https://github.com/gafbaf-fun/failed-candidate-d-order-flow-open-interest-btc-eth-divergence/blob/main/reports/candidate_d_dev_v2.md) and an external public study.  
> **Non-Negotiable Firewall:** This specification covers **`2021-12-01` through `2023-12-31` UTC ONLY**. All data on or after **`2024-01-01 00:00:00 UTC`** remains **100% sealed and untouched**.

---

## 1. Executive Thesis & Failure-Mode Firewall

Two prior empirical audits closed naive lower-timeframe automation of that curriculum:
1. **an external public study (Dec 2026):** Mechanical 1h liquidity-sweep rules failed 792-config holdout testing (`−0.068R` OOS, `n=97`), and pre-arrival Hyperliquid liquidation heatmaps showed zero placement edge (`47th` percentile, `p=0.77`).
2. **Candidate D v2 Closeout (`2026-12-18`):** Multi-group 30m Binance order-flow confirmation produced a real `+13` to `+27 bp` gross per-trade gradient (`single −6.2 bp` → `two_plus +7.2 bp` → `triple +20.6 bp` at 24h), **but** 30m turnover (`671–1,227` trades) burned `$15k–$33k` in `20 bps` RT fees (`23/24` policies lost capital; cumulative `CSCV PBO = 45.7%–61.4%`; `max DSR(100) = 0.01%`).

**Candidate E Hypothesis:** Rather than firing high-churn 30m standalone entries, operate a clean, low-turnover **Higher-Timeframe (`12H`) trend-following anchor** on `BTCUSDT` & `ETHUSDT` where average swing amplitudes (`400–1,500 bps`) clear `20 bps` base (`40 bps` stress) round-trip friction by `10×–50×`, and test four **orthogonal, strictly causal Tier 2 overlays** (positioning/funding deformation, ATR-normalized cascade lock, `d_v2` early-exit override, and partial-exit / late-bear runner management) via controlled single-overlay ablations.

### Explicitly Forbidden Anti-Patterns (Hard Specification Exclusions)

| Excluded Pattern | Prior Falsification / Rationale | Candidate E Guardrail |
|---|---|---|
| Standalone 30m candle-proxy entries | Candidate D v2 (`N=48`, 23/24 lost capital net of 20 bps RT fees) | Base entries restricted strictly to `12H` UTC trend clock; `d_v2` signals restricted strictly to **hold/exit override** on already-open HTF positions (Overlay C) |
| Naive prior-high/low sweep-and-reclaim bots | External study Test 1 (`−0.068R` OOS across 792 configs) | Zero liquidity-sweep entry triggers anywhere in Candidate E |
| Single-venue Hyperliquid liquidation heatmaps | External study Test 2 (`p=0.77`) + zero 2021–2023 historical archive | Excluded; Overlay A uses verified Binance 8h funding + 5m OI only |
| Fixed nominal magic numbers (`7.12%`, `$700–$1,300`, `$75k`) | Regime-fragile across volatility & price-level eras | Every stop, bounce separator, and target is dimensionless (`ATR_14`-scaled or rolling causal quantile) |
| X/social sentiment scraping or qualitative chart dots | Non-reproducible, severe hindsight/label drift (`02.07`, `06.03`, `06.04`) | Replaced exclusively by revealed derivatives positioning (`F_deform` + OI flush) |
| Unverified automatic breakeven-stop ritual (`03.02`) | Cuts right-tail trend winners on normal noise retests | Never hardcoded; isolated as explicit `no_be` vs. `be_stop` ablation in Overlay D |

---

## 2. Scope, Holdout Firewall & Point-in-Time Data Audit

### 2.1 Windows, Clocks & Governance Invariants

- **Development Window:** `2021-12-01 00:00:00 UTC` through `2023-12-31 23:59:59 UTC` (`761` calendar days, `25` months, `1,522` `12H` bars per symbol).
- **Warmup Window:** First `60` calendar days (`2021-12-01` through `2022-01-29` UTC; `120` `12H` bars / `60` `1D` bars / `180` 8h funding slots / `2,880` 30m slots). **Every rolling window in Candidate E is strictly `<= 60` calendar days** so all indicators are fully initialized by `2022-01-30 00:00 UTC` with zero warm-up leakage or missing-history truncation.
- **Canonical Contest Grid:** Identical **`482` NYSE closes** (`2022-01-31 21:00 UTC` through `2023-12-29 21:00 UTC`) used in Candidate D v1 & v2 (`data/candidate_d/spy/2021-12-01-2023-12-31/1797559891180/rows.parquet`). Secondary continuous crypto-calendar diagnostics are also computed on UTC daily marks (`00:00 UTC`).
- **Frozen Evaluation Firewall:** Every Candidate E loader, feature generator, and simulator MUST enforce `end < date(2024, 1, 1)` by default (`allow_eval: bool = False`). Zero `2024+` bars, prices, funding rates, or SPY closes may be read, printed, or computed during development.
- **Governing Reference Venue (`04.08`):** Binance USD-M Perpetual (`BTCUSDT`, `ETHUSDT`) is pinned as the single canonical signal-calculation oracle (`data/candidate_d/binance/{SYM}/perp/`), eliminating cross-venue mismatch. Execution fills occur on the exact traded leg (`spot` for spot longs; `perp` for perp shorts) using verified 5m bars from the same pinned archive (`archive_cutoff_ms = 1797569637907`, `2026-12-18T04:53:57.907Z`).

### 2.2 Audited Data Inventory (`data/candidate_d/`, `2021-12-01`–`2023-12-31`)

Audited directly via `d_sim.load_market_data`, `d_v2_signals._load_funding_for_symbol`, and frozen manifests at `cutoff_ms = 1797569637907` (strictly `<= 2023-12-31`):

| Feed / Asset | Cached Path | Verified Dev Coverage (`2021-12-01..2023-12-31`) | Exact Gaps / Excluded Days | Readiness |
|---|---|---|---|---|
| `BTCUSDT` Perp 5m | `data/candidate_d/binance/BTCUSDT/perp/` | `218,304 / 219,168` bars (**99.61%**) | `3` days excluded by 30m ref-mismatch: `2022-06-23`, `2022-07-04`, `2023-11-14` | **READY** |
| `ETHUSDT` Perp 5m | `data/candidate_d/binance/ETHUSDT/perp/` | `218,016 / 219,168` bars (**99.47%**) | `4` days excluded by 30m ref-mismatch: `2022-05-01`, `2022-06-23`, `2022-07-04`, `2023-11-14` | **READY** |
| `BTCUSDT` Spot 5m | `data/candidate_d/binance/BTCUSDT/spot/` | `218,592 / 219,168` bars (**99.74%**) | `2` missing days: `2021-12-24` (warmup), `2023-03-24` (Binance spot outage) | **READY** |
| `ETHUSDT` Spot 5m | `data/candidate_d/binance/ETHUSDT/spot/` | `218,592 / 219,168` bars (**99.74%**) | `2` missing days: `2021-12-24` (warmup), `2023-03-24` (Binance spot outage) | **READY** |
| `BTCUSDT` & `ETHUSDT` 5m OI (`metrics`) | `data/candidate_d/binance/{SYM}/metrics/` | `761 / 761` days; `219,158 / 219,168` 5m slots (**99.995%**) | `10` missing 5m slots across `6` days: `5` warmup days (`2021-12-04` [3], `12-15` [1], `12-24` [1], `12-29` [1], `12-31` [1]) + `1` post-warmup day (`2023-09-12` [3]) | **READY** |
| `BTCUSDT` & `ETHUSDT` 8h Funding | `data/candidate_d/binance/{SYM}/funding/` | `25 / 25` months; `2,283 / 2,283` 8h slots (**100.00%**) | **`0` missing, `0` duplicate, `0` invalid slots** | **READY (100%)** |
| `SPY` DRIP Benchmark | `data/candidate_d/spy/2021-12-01-2023-12-31/1797559891180/rows.parquet` | `523` NYSE sessions (`482` post-warmup: `2022-01-31..2023-12-29`) | **`0` gaps**; verified DRIP total return | **READY (100%)** |
| Frozen `d_v2` 30m Signals | `data/candidate_d/events_v2/2021-12-01-2023-12-31-1797569637907/events.parquet` | `73,056` rows (`36,528` 30m slots × 2 symbols), `8,996` triggers | Directly reusable for Overlay C; SHA-256 pinned | **READY (100%)** |

### 2.3 Explicit Coverage Gaps & Fail-Closed Handling Rules

1. **Zero pre-`2021-12-01` Binance history in `data/candidate_d/` (`pre-dev_count = 0`):** Any indicator needing `> 60` calendar days of warmup (e.g., 200-day SMA) is **prohibited** so Candidate E starts cleanly on the exact `482`-session contest grid (`2022-01-31..2023-12-29`).
2. **Excluded Perp/Spot days (3–4 perp days, 2 spot days):** No price imputation or forward-filling is allowed.
   - `12H` bar aggregation from 5m perp bars requires **all `144` constituent 5m bars valid** (`open_ms % 43_200_000 == 0`). If any 5m bar is missing, the `12H` bar is flagged `bar_valid = False` (`NaN` OHLCV).
   - On `bar_valid = False`, EMAs and rolling states **freeze without updating** (and emit **no new entry signal**); open positions retain their active state and any triggered exit defers via `d_sim._find_exit_bar` to the first verified 5m open within `<= 24h` (tagged `delayed_exit_missing_data`).
   - On `2023-03-24` (Binance spot outage), spot long entries are skipped as `missed_missing_entry` (`04.02`, `06.01`), and open spot exits defer cleanly to the first verified post-outage 5m spot open.
3. **Out-of-Scope Feeds (Not Archived for `2021–2023`):** Historical Hyperliquid L2 depth/cohorts (`data/candidate_d/hyperliquid/` begins prospectively Dec 2026), point-in-time FOMC/CPI release timestamps, and lagged BTC miner electricity cost series do **not** exist in the pinned `2021–2023` archive and are therefore excluded from Candidate E v1. Do **not** mix `data/cache/` Yahoo/Hyperliquid daily files into Candidate E (prevents venue/timestamp mismatch with Binance 5m execution).

---

## 3. Clean HTF Base Anchor Specification (`htf_trend_only`)

### 3.1 Canonical `12H` Bar & Causal `1D` `ATR_14` Construction

- **Primary Decision Clock (`12H` UTC):** Bars cover `[00:00, 12:00)` and `[12:00, 24:00)` UTC (`step_12h_ms = 43_200_000`), aggregated strictly from verified Binance 5m USD-M perp bars (`144` 5m bars per `12H` bar; open = first 5m open, high = max, low = min, close = last 5m close, volume = sum, delta = `sum(2 * taker_buy - volume)`).
- **Decision Availability & Execution Causality:** Any signal evaluated on `12H` bar `t` closing at `end_ms` is stamped `model_available_ms = end_ms + 300_000` (+5 minutes, matching `d_sim.py`). Execution occurs strictly at the 5m bar open at `entry_ms = model_available_ms + extra_delay_ms` (`00:05 UTC` or `12:05 UTC` in base case). Thus every signal is strictly causal (`shift(1)` relative to realized returns from `entry_ms` onward).
- **Causal Daily `ATR_14(t)` (Dimensionless Volatility Unit):**
  - Construct completed UTC `1D` bars `d` (`[00:00, 24:00)` UTC, `288` verified 5m perp bars). Days missing any 5m bar are `NaN`.
  - Daily True Range: `TR(d) = max(H_d - L_d, |H_d - C_{d-1}|, |L_d - C_{d-1}|)` (where `C_{d-1}` is the most recent prior valid daily close within `<= 3` days).
  - `ATR_14(d) = mean(TR_{d-13 .. d})` with `min_periods = 11` (allowing for up to 3 excluded mismatch days inside any 14-day window without breaking continuity).
  - At any `12H` decision bar `t` closing at `end_ms(t)`, bind `ATR_14(t)` via strict backward `asof` lookup to the latest completed UTC daily bar with `day_end_ms <= end_ms(t)` (max age `<= 3` days; otherwise `NaN` fail-closed).
- **Causal Annualized Volatility `sigma_hat(t)`:**
  - From contiguous 1-day valid UTC `1D` log returns `r_d = ln(C_d / C_{d-1})` (NaN when day `d-1` is invalid so multi-day gaps never distort 1-day variance), compute `sigma_hat(d) = sqrt(365) * std(r_{d-19 .. d}, ddof=1)` (`min_periods = 15`), bound causally to `12H` bar `t` via `day_end_ms <= end_ms(t)`.

### 3.2 Base Trend Entry, Exit & Dual-Tier Stop Rules

- **Causal Trend Filters (on valid `12H` perp closes):**
  - `EMA_fast(t) = EMA(close, span=20, adjust=False)` (`10` calendar days).
  - `EMA_slow(t) = EMA(close, span=60, adjust=False)` (`30` calendar days; `< 2%` initial-value weight remaining after `120`-bar / `60`-day warmup).
- **Directional State at `12H` Close `t`:**
  - `base_dir(t) = "long"` iff `bar_valid(t)` AND `EMA_fast(t) > EMA_slow(t)` AND `close(t) > EMA_slow(t)`.
  - `base_dir(t) = "short"` iff `bar_valid(t)` AND `EMA_fast(t) < EMA_slow(t)` AND `close(t) < EMA_slow(t)`.
  - `base_dir(t) = "neutral"` otherwise (natural hysteresis dead-zone when price and fast EMA disagree around `EMA_slow`, eliminating flip-flop churn).
- **Cost-Hurdle Selectivity Gate (`05.04`):**
  - Initial 1R risk distance at entry decision bar `t`: `R_1(t) = 2.5 * ATR_14(t)`.
  - Reject any entry where `R_1(t) / close(t) < 0.0060` (`60 bps` = `3 ×` base `20 bps` round-trip friction).
- **Dual-Tier Invalidation & Exit State Machine (`03.01`, `04.07`, `04.11`):**
  1. **Tier 1 — Soft Structural Trailing Stop (12H bar-close confirmed, eliminates wick stop-hunts):**
     - On entry at bar `t_0` with fill reference `entry_open` and `R_1 = 2.5 * ATR_14(t_0)`:
       - Long initial `soft_stop = entry_open - 2.5 * ATR_14(t_0)`; at each subsequent valid `12H` close `t`, update `soft_stop(t) = max(soft_stop(t-1), peak_close_since_entry(t) - 2.5 * ATR_14(t))`.
       - Short initial `soft_stop = entry_open + 2.5 * ATR_14(t_0)`; at each subsequent valid `12H` close `t`, update `soft_stop(t) = min(soft_stop(t-1), trough_close_since_entry(t) + 2.5 * ATR_14(t))`.
     - Trigger full soft exit at `end_ms(t) + 300_000` (5m open) if:
       - Long: `close(t) < soft_stop(t)` OR `base_dir(t) == "short"`.
       - Short: `close(t) > soft_stop(t)` OR `base_dir(t) == "long"`.
     - If an exit triggers due to `base_dir(t)` flipping directly opposite (`long <-> short`), close the prior leg first at `t_exit = end_ms(t) + 300_000` and allow the opposite entry on the same timestamp only after exit settlement (identical to `d_sim.py` step 1 -> step 5 ordering).
     - **Soft-Stop Re-Entry Guard (`03.05`, anti-churn):** After a `soft_stop` exit on `(symbol, side)`, block same-side re-entry (preventing same-bar re-entry churn while `base_dir` remains `side`) until **EITHER** (a) `base_dir` resets (leaves `side` on at least one valid `12H` bar before re-establishing `side`) **OR** (b) at least `2` `12H` bars (`24H`) have elapsed AND `close(t)` breaks past the exited campaign's extreme (`close(t) > exited_peak_close` for long; `close(t) < exited_trough_close` for short).
  2. **Tier 2 — Resting Exchange Hard Disaster Stop (5m intrabar enforcement):**
     - Fixed at entry: `hard_stop = entry_open - 4.0 * ATR_14(t_0)` (long) or `entry_open + 4.0 * ATR_14(t_0)` (short).
     - Checked sequentially on every verified 5m bar in `[entry_ms, ...)`: triggers when `low <= hard_stop` (long) or `high >= hard_stop` (short), filled conservatively at `min(bar_open, hard_stop)` (long) or `max(bar_open, hard_stop)` (short) plus slippage & fees, with adverse stop-first ambiguity resolution (`d_sim.py` convention).
     - After a hard-stop exit, enforce a `2`-bar (`24H`) `COOLDOWN` (`03.05`) on same-direction re-entry.

### 3.3 Shared Capital Ledger, Vol-Target Sizing & Execution Costs

- **Ledger Invariants (1:1 parity with `d_sim.py`):**
  - Initial capital: `$100,000.00` shared across `BTCUSDT` and `ETHUSDT`; `0%` cash yield.
  - Per-asset cap: `per_asset_cap = 0.50` (`<= 50%` of current MTM equity per asset); `max_gross_leverage = 1.00`.
  - Simultaneous BTC + ETH entries compute total equity once and scale pro-rata if aggregate demand exceeds available cash or `max_gross_leverage`.
  - Max 1 base campaign per asset (no discretionary pyramiding; only Overlay B2's pre-budgeted `3 × 1/3` tranches capped strictly at `<= 1.0 × target_notional`, and Overlay D5's explicit segregated `spot_sleeve` + `perp_hedge_sleeve` subject to aggregate `gross_exposure <= 1.0x` equity).
  - Terminal liquidation: `charge_terminal_liquidation = True` at `2023-12-29 21:00 UTC` using latest completed 5m close `<= window_end_ms`.
- **Inverse-Volatility Sizing + Risk Cap (`03.04`, Crash-Guard):**
  - Target annualized per-asset sleeve volatility: `sigma_target = 0.35`.
  - Vol-scaled allocation weight: `w_vol(t) = 0.50 * clip(sigma_target / sigma_hat(t), 0.25, 1.00)`.
  - Hard 1R risk cap (`2.5%` equity per `1R = 2.5 * ATR_14`, bounding disaster-stop tail loss at `<= 4.0%` equity):
    `w_risk(t) = 0.025 / (R_1(t) / close(t))`
  - Final base target notional: `N_base(t) = equity(t) * min(0.50, w_vol(t), w_risk(t))`.
- **Execution Friction & Realized Funding:**
  - Base costs: `5 bps` fee + `5 bps` slippage per side (`20 bps` round-trip). Stress test: `10 bps` fee + `10 bps` slippage (`40 bps` RT).
  - Execution arms:
    - `spot_long_perp_short` (`SLPS`, primary): Longs execute on Binance spot (`0` funding); shorts execute on Binance USD-M perp with exact realized signed 8h Binance funding (`d_sim.funding_cashflows`, `max_mark_age_ms = 600_000`). On the 3–4 excluded Binance perp reconciliation days (`2022-05-01` ETH, `2022-06-23`, `2022-07-04`, `2023-11-14`) where perp 5m bars are absent while 8h funding rates are 100% present, mark the funding notional causally using the verified Binance `spot` 5m close (`<= 10m` max age, zero staleness) and log `n_spot_fallback_funding_marks` transparently; if both perp and spot 5m marks are absent, increment `missing_funding_marks` and fail Gate 9 closed.
    - `long_spot` (secondary): Longs on Binance spot; short signals remain in cash.
- **4-State Immutable Audit Log (`06.01`):** Every simulation records `SIGNAL -> INTENT -> ORDER -> FILL / SKIPPED` (`missed_missing_entry`, `blocked_overlay`, `insufficient_capital`, `delayed_exit_missing_data`), never converting missed signals into fictional fills (`04.02`).

---

## 4. Pre-Registered Tier 2 Overlays (Exact Causal Formulas)

Each overlay modifies **only** its declared layer (sizing/gating, regime state, early exit, or take-profit/runner) on top of the identical Clean HTF Base Anchor.

### 4.1 Overlay A — Funding-Time Deformation Crowding Modulator (`01.08`, `02.05`, `06.04`)

**Hypothesis:** Persistent one-sided perpetual funding paid *while price fails to travel* signals trapped crowding ("sentiment deforming in time while price remains stationary," `01.08`). Entering fresh trend exposure in the crowded direction before an OI flush (`02.05`) suffers poor risk/reward; cutting size or gating until an OI liquidation reset improves risk-adjusted net wealth without suppressing uncrowded breakouts.

1. **Causal Standardized 8h Funding `f_std(k)`:**
   - Using realized Binance 8h funding rates `r_k` (`00:00`, `08:00`, `16:00` UTC), compute strictly prior (`shift(1)`) 30-day (`90`-slot, `min_periods = 45`) root-mean-square scale:
     $$\text{scale}_f(k) = \max\!\left(\sqrt{\frac{1}{n}\sum_{i} r_{k-i}^2},\; 0.0001\right)$$
     *(Using RMS centered at zero instead of a demeaned z-score preserves the true economic sign of who is paying funding even during sustained multi-week bull/bear regimes, while the `1 bp` floor prevents blow-up during near-zero funding.)*
   - Signed standardized funding:
     $$f_{\text{std}}(k) = \operatorname{clip}\!\left(\frac{r_k}{\text{scale}_f(k)},\; -4.0,\; +4.0\right)$$
2. **Funding-Time Deformation Score `F_deform(t)` (at `12H` close `end_ms(t)`):**
   - Let `k_t` be the latest realized 8h funding slot with `slot_ms <= end_ms(t)` (staleness check: `end_ms(t) - slot_ms(k_t) <= 16h`, else `NaN`).
   - Over window `W = 21` 8h slots (`7` calendar days = `14` `12H` bars):
     - Cumulative signed funding pressure: $S_W(t) = \sum_{j=0}^{20} \operatorname{sign}(r_{k_t - j})\cdot |f_{\text{std}}(k_t - j)| = \sum_{j=0}^{20} f_{\text{std}}(k_t - j)$.
     - Stationary price-travel denominator: let $\text{ret}_{7d}(t) = \ln(C_t / C_{t-14})$ and $\sigma_{12h}(t) = \operatorname{std}(\ln(C_u / C_{u-1}),\; u \in [t-60, t-1])$ (strictly `shift(1)`, `min_periods = 30`). Expected 7-day 1-sigma travel is $\text{vol}_{7d}(t) = \sigma_{12h}(t)\sqrt{14}$.
     - Exact score:
       $$F_{\text{deform}}(t) = \frac{S_W(t)}{1 + \dfrac{|\text{ret}_{7d}(t)|}{\max(\text{vol}_{7d}(t),\; 10^{-4})}}$$
   - **Causal Crowding Threshold:** $q_{\text{def},80}(t) = \text{quantile}_{0.80}\!\left(|F_{\text{deform}}|,\; \text{window}=120\text{ bars (60d)},\; \text{shift}(1),\; \text{min\_periods}=60\right)$. *(With `min_periods = 45` on `scale_f` and `min_periods = 60` on `q_def_80`, both `F_deform` and `q_def_80` are 100% initialized by day 53—strictly before the 60-day warmup ends on `2022-01-30`!)*
     - `ovA_available(t)` $\iff$ both $F_{\text{deform}}(t)$ and $q_{\text{def},80}(t)$ are finite. When `not ovA_available(t)`, Overlay A fails closed (applies conservative `0.50x` haircut under `A1`, or blocks entry as `blocked_overlay_unavailable` under `A2`) rather than assuming "not crowded."
     - `crowded_long(t)` $\iff \text{ovA\_available}(t) \land (F_{\text{deform}}(t) > q_{\text{def},80}(t))$
     - `crowded_short(t)` $\iff \text{ovA\_available}(t) \land (F_{\text{deform}}(t) < -q_{\text{def},80}(t))$
3. **OI Flush Gate (`02.05`):**
   - Sample verified Binance 5m `metrics` OI strictly at `end_ms(t) - 300_000` (last 5m sample before `12H` close, matching `d_events.py`; fail-closed `NaN` if missing).
   - 24-hour (`2`-bar) fractional OI change: $\Delta\text{OI}_{24h}(t) = \text{OI}(t)/\text{OI}(t-2) - 1.0$.
   - Causal flush threshold: $q_{\text{oi},75}(t) = \text{quantile}_{0.75}(|\Delta\text{OI}_{24h}|,\; \text{window}=120,\; \text{shift}(1),\; \text{min\_periods}=60)$.
   - `oi_flush_recent(t)` is `True` iff there exists `u` in `[t-3, t]` (trailing `48h`, strictly causal) such that $\Delta\text{OI}_{24h}(u) < -q_{\text{oi},75}(u)$ **OR** a funding sign flip occurred opposing the crowded side across the trailing `6` 8h slots (`end_ms(t) - 48h < slot_ms <= end_ms(t)`).
4. **Pre-Registered Overlay A Action Variants (Zero Standalone Entries):**
   - **`A1` (Crowding Haircut):** On any new base HTF entry where `crowded_same_side(t) == True` AND `oi_flush_recent(t) == False`, scale entry notional by **`0.50`** (`N = 0.50 * N_base`). Otherwise `1.00 * N_base`.
   - **`A2` (Hard Crowding Gate + Post-Flush Release):** Block new base HTF entry (`0.00x`) while `crowded_same_side(t) == True` AND `oi_flush_recent(t) == False`. Entry unlocks at `1.00 * N_base` as soon as `oi_flush_recent(t)` turns `True` or `crowded_same_side(t)` clears while `base_dir(t)` remains active.
- **Known Failure Mode to Monitor:** During runaway parabolic mania (e.g., Q4 2023 ETF anticipation), persistently positive funding can stay elevated while price grinds steadily higher, causing `A2` to sit out part of a trend. Comparing `A1` (50% haircut) vs. `A2` (hard gate) explicitly quantifies this opportunity-cost vs. drawdown-avoidance tradeoff.

### 4.2 Overlay B — Vol-Normalized Cascade Lock & Staged Re-Entry (`02.08`, `02.09`, `04.12`)

**Hypothesis:** Sharp multi-ATR selloffs (`CASCADE`) frequently produce deadly failed bottom-fishing longs before a base forms (`02.08`). Replacing the curriculum's nominal `7.12%` bounce with an ATR-scaled separator (`02.09`) locks out premature long re-entries during cascades and optionally structures recovery into three confirmed tranches (`04.12`).

1. **Causal Inputs (evaluated at valid `12H` close `t`):**
   - `high_20d(t) = max(high(u), u in [t-40, t-1])` (trailing 20-day high, strictly `shift(1)`).
   - `dd_atr(t) = (close(t) - high_20d(t)) / ATR_14(t)`.
2. **Deterministic 3-State Regime Machine (per symbol, initialized `NORMAL` at end of warmup):**
   - **`NORMAL -> CASCADE`:** Fires when `dd_atr(t) <= -3.5` AND `close(t) < EMA_slow(t)`. Initialize `cascade_low = low(t)`, `cascade_bars = 0`.
   - **In `CASCADE`:**
     - Update `cascade_low = min(cascade_low, low(t))`, `cascade_bars += 1`.
     - Compute vol-normalized bounce separator:
       $$\text{bounce\_atr}(t) = \frac{\text{close}(t) - \text{cascade\_low}(t)}{\text{ATR}_{14}(t)}$$
     - **Hard Bottom-Fishing Lock:** All new base long entries are **blocked** (`0.00x`). Base short entries remain unrestricted.
     - **`CASCADE -> RANGE_FORMING`:** Fires when `bounce_atr(t) >= k2` (`k2 ∈ {2.0, 2.5}`, pre-registered) AND `cascade_bars >= 4` (`>= 48h` since cascade onset). Record `range_low = cascade_low`, `range_bars = 0`.
   - **In `RANGE_FORMING`:**
     - **Failure Revert (`RANGE_FORMING -> CASCADE`):** If `close(t) < range_low`, revert immediately to `CASCADE` (`cascade_low = low(t)`, `cascade_bars = 0`), stopping out any Stage 1/2 bottom tranches per their structural stop.
     - Otherwise `range_bars += 1`.
     - **`RANGE_FORMING -> NORMAL`:** Fires when `base_dir(t) == "long"` (full HTF trend reclaim) OR `range_bars >= 28` (`14` calendar days holding above `range_low`).
3. **Pre-Registered Overlay B Action Variants:**
   - **`B1` (Cascade Lock Only, `k2 ∈ {2.0, 2.5}`):** Blocks all base long entries while state is `CASCADE`; allows normal base HTF long entries once state transitions out of `CASCADE` and `base_dir(t) == "long"`.
   - **`B2` (Cascade Lock + 3-Tranche Staged Re-Entry, `k2 = 2.0`, `04.12`):**
     - Total staged notional across all 3 tranches is strictly capped at `<= 1.00 * N_base(t)`.
     - **Stage 1 (`1/3` of `N_base`):** Enter long on exact `CASCADE -> RANGE_FORMING` transition (`bounce_atr >= 2.0`). Under `SLPS`, if a base short position is still open on the same symbol when `CASCADE -> RANGE_FORMING` fires, close the short first at `exec_t` (`ovB_stage1_short_cover`) and then open Stage 1 after settlement (if an open long already exists, log `SKIPPED blocked_already_open` to `skipped` and `audit_log`). Initial soft invalidation = `range_low - 0.5 * ATR_14(t)`; hard stop = `range_low - 1.5 * ATR_14(t)`.
     - **Stage 2 (`+1/3` of `N_base`):** Enter once during `RANGE_FORMING` on a confirmed higher-low retest: `range_bars >= 4` (`>= 48h` after Stage 1), `low(t) <= range_low + 1.0 * ATR_14(t)`, AND `close(t) > range_low + 1.25 * ATR_14(t)`.
     - **Stage 3 (fill to `100%` of `N_base`):** Enter on `RANGE_FORMING -> NORMAL` when `base_dir(t) == "long"`, adding remaining budget (`1/3` if Stage 2 filled, or `2/3` if Stage 2 was never triggered — strictly honoring `04.02` with zero fictional fills; if Stage 2 and Stage 3 coincide on the same bar, Stage 3 takes precedence and fills to `100%` of `N_base`).
     - **Most-Vulnerable-First Trimming (`01.03`, `04.09`):** Any partial exit/de-risking closes tranches sorted by `(unrealized_R ascending, entry_timestamp descending)`.
- **Known Failure Mode to Monitor:** Sharp V-shaped crash recoveries (e.g., March 2023 SVB USDC depeg rebound) can transition quickly and miss early rebound gains under `B1` (`k2 = 2.5`), while `B2` Stage 1 can absorb extra stop-outs during multi-leg bear cascades (May–June 2022 LUNA/3AC).

### 4.3 Overlay C — `d_v2` Order-Flow Reversal Hold/Exit Override (`02.04`, `03.07`)

**Hypothesis:** Candidate D v2's `events_v2` multi-group order-flow signal (`absorption` / `flow_group`, `positioning`, `cross` ETH/BTC MMD) failed as a standalone 30m entry trigger because `+7` to `+21 bp` gross lift could not pay `20 bps` RT entry+exit fees. Repurposed strictly as an **asymmetric hold/exit override on already-open HTF positions** (`02.04` "confirm continuation by absence of reversal signs", `03.07` "exit before invalidation on opposing flow + ETH/BTC MMD"), it adds **zero new entry turnover** while potentially cutting late-trend giveback.

1. **Frozen Causal Signal Source:** Direct read-only join to pinned `data/candidate_d/events_v2/2021-12-01-2023-12-31-1797569637907/events.parquet` (`30m` grid, `model_available_ms = end_ms + 300_000`, `confirm_window = 4` bars = 2h).
2. **Minimum Hold Guard:** To avoid entry-bar microstructure noise, Overlay C only monitors open HTF positions once `m_avail_ms >= pos.entry_ms + 43_200_000` (`>= 12H` after HTF entry).
3. **Opposing Reversal Predicates** (for open position `pos_side ∈ {"long", "short"}`, `opp_side = opposite(pos_side)`):
   - **`C_two_plus`:** `event == True` AND `two_plus == True` (`votes >= 2`) AND `direction == opp_side`.
   - **`C_flow_cross` (`03.07` specific):** `event == True` AND `direction == opp_side` AND `flow_group == opp_side` AND `cross == opp_side` (opposing spot/perp delta or absorption **plus** opposing ETH/BTC MMD divergence).
4. **Pre-Registered Overlay C Management Variants (Zero Standalone Entries & Zero Added Entry Turnover):**
   - **`C1` (Partial De-Risk + Stop Tightening on `C_two_plus`):** On first firing of `C_two_plus` during a trade, close **`50%`** of open quantity at the `model_available_ms` 5m open and tighten the active `12H` soft trailing stop multiplier from `2.5 * ATR_14` to **`1.25 * ATR_14`** (causally on subsequent `12H` closes). If `C_two_plus` fires a second time `>= 24H` after the first partial, close the remaining `50%` and engage the regime-reset lock below.
   - **`C2` (Full Early Exit on `C_two_plus`):** Close **`100%`** of the open position at `model_available_ms` 5m open and engage the regime-reset lock below.
   - **`C3` (Full Early Exit on `C_flow_cross`):** Identical to `C2` using the stricter `C_flow_cross` (`flow_group + cross` ETH/BTC MMD) predicate.
   - **Zero-Added-Turnover Regime-Reset Lock (`03.05`):** After ANY full exit of a campaign that experienced an Overlay C action (`C2` full exit, `C3` full exit, `C1` second partial closing remaining `50%`, OR any subsequent `soft_stop`/`hard_stop`/`be_stop` exit of a campaign that already had a `C1` first partial), block same-side re-entry on that symbol until **`base_dir(t) == opposite(side)`** on at least one valid `12H` bar (ignoring brief mid-trend `neutral` flicker so Overlay C cannot split one base campaign into multiple entries and strictly guarantees `n_base_campaigns <= base_stack`).
5. **Mandatory Matched-Frequency Placebo Control (Iterative Self-Consistent Top-Up Algorithm):** Built per `(arm, A/B stack, mode)` on the placebo's own simulated trajectory (starting from empty triggers `{}` on `replace(config, overlay_c=mode_overlay)`, iteratively sampling uniform random 30m triggers on untriggered eligible open campaigns `>= 12H` for any `(symbol, side)` first-trigger deficit and on `>= 24H` post-`partial_1` open campaigns for any `tighten` second-trigger deficit up to `max_iters = 25`, without inspecting equity/returns). In `tighten` mode, while second triggers are still needed, first triggers go preferentially to campaigns long enough (`>= 36H`) to fit a second trigger `>= 24H` later; if an iteration adds nothing and a second-trigger deficit remains, a campaign's first trigger may be moved earlier into `[entry + 12H, final_exit - 24H)`, at most once per campaign, to make room. The reported iteration maximizes `(total_matched, -overshoot)` with per-bucket capped `achieved_ratio = sum(min(achieved, target)) / sum(target)` (noting that favoring longer campaigns in `tighten` mode should be weighed when interpreting C1/ABC placebo spreads). Overlay C only passes Gate 4 if it beats its like-for-like placebo with `achieved_ratio >= 0.90` (and for `#18`, also beats `e_combo_AB__slps`).
- **Known Failure Mode to Monitor:** Prematurely exiting strong trends during brief mid-trend absorption spikes, forfeiting right-tail trend returns (the exact reason Overlay C is judged on **net terminal wealth & Sharpe**, never win rate or per-exit "saved drawdown" alone).

### 4.4 Overlay D — Partial-Exit (`f = 1/(1+R)`), BE-Stop & Late-Bear Runner Ablation (`01.06`, `03.02`, `04.04`, `04.05`)

**Hypothesis:** Taking partial profits via the curriculum's breakeven-risk fraction `f = 1 / (1 + R)` (`04.04`) increases win rate, but in right-skewed crypto trends may reduce terminal wealth—and blindly moving stops to breakeven (`03.02`) may worsen outcomes further by getting wicked out of trends. Separately, retaining a `30%` residual macro short runner (`01.06`) until confirmed bullish HTF reversal may cushion late-bear spot whipsaws net of funding.

1. **Exact Fee-Adjusted Partial Take-Profit Formula (`04.04`):**
   - Initial 1R risk unit at entry: `R_1 = 2.5 * ATR_14(t_0)`, fractional risk `r_pct = R_1 / entry_open`.
   - Target price at multiple `R_tp ∈ {1.5, 2.0}`: `TP1 = entry_open * (1 + sign * R_tp * r_pct)`.
   - Fee-adjusted breakeven partial fraction (`c_rt = 0.0020` base RT cost):
     $$f_{\text{net}}(R_{\text{tp}}) = \operatorname{clip}\!\left(\frac{1 + c_{\text{rt}} / r_{\text{pct}}}{1 + R_{\text{tp}}},\; 0.20,\; 0.60\right)$$
     *(For typical `r_pct ≈ 0.08–0.12`, `f_net(2.0) ≈ 34%` vs. theoretical `33.3%`, and `f_net(1.5) ≈ 41%` vs. theoretical `40.0%`.)*
   - **Honest Limit Fill-Through (`04.06`, `04.11`):** Checked on verified 5m bars (`high > TP1` for longs; `low < TP1` for shorts — **strict inequality fill-through**, never exact wick touches). Upon fill, close `f_net` of quantity at `TP1` (minus taker/maker base fee & slippage for conservatism) and trail the remaining `1 - f_net` runner.
2. **Explicit Head-to-Head No-BE vs. BE-Stop Comparison (`03.02`):**
   - **`no_be` (`D1`, `D3`):** After TP1 fills, remaining runner retains the original structural `2.5 * ATR_14` `12H` trailing stop (`soft_stop` untouched).
   - **`be_stop` (`D2`, `D4`):** After TP1 fills, floor the remaining runner's stop at fee-adjusted breakeven `BE = entry_open * (1 + sign * 0.0020)` (enforced intrabar on 5m bars: `low <= BE` for longs, `high >= BE` for shorts), while continuing to trail upward/downward with `2.5 * ATR_14`.
3. **Late-Bear `30%` Macro Short Runner Hedge (`D5`, `01.06`):**
   - Applies to `SLPS` perp short campaigns that achieve `>= 2.0R` unrealized profit at any `12H` close.
   - When the base short exit triggers (`close(t) > soft_stop(t)` or `base_dir(t)` exits `"short"`), close **`70%`** of the perp short and transfer the remaining **`30%`** into a segregated `perp_hedge_sleeve` with resting hard stop at `BE = entry_open * (1 - 0.0020)` and actual realized 8h Binance funding settled continuously.
   - The `30%` residual short runner remains open until **confirmed multi-week HTF bullish flip**: `EMA_fast(t) > EMA_slow(t)` AND `close(t) > EMA_slow(t) + 1.0 * ATR_14(t)` for **`2` consecutive valid `12H` closes** (or `BE` stop hit).
   - While `perp_hedge_sleeve` is active, `spot_sleeve` (or any subsequent base entry) remains strictly subject to BOTH the per-asset gross cap (`|base_notional_sym| + |perp_hedge_notional_sym| <= 0.50 * equity(t)`) AND total portfolio gross leverage (`<= 1.0 * equity(t)`) (`01.05`, `01.06`). Max `1` active hedge runner per symbol: if a fresh base short later qualifies for a runner while a hedge runner is already open on that symbol, it closes `100%`.
- **Known Failure Mode to Monitor:** Paying positive or adverse funding on a lingering 30% short runner during a choppy base, or surrendering trend upside under `D1–D4` partials compared to `htf_trend_only__slps` (full trailing exit).

---

## 5. Frozen Trial Budget (`N_E = 20`) & Mandatory Controls

All policies below are frozen **prior to computing a single return**. No parameter tuning, threshold sweeps, or post-hoc combinations may be added without incrementing version (`v2`), bumping `N_cumulative`, and re-registering a new document (`03.09`).

### 5.1 Mandatory Controls & Benchmarks (6 Runs — Tracked Outside `N_E`)

| ID | Control / Benchmark | Purpose |
|---|---|---|
| `ctrl_spy` | `spy_buy_hold` (DRIP, 482 NYSE closes) | External wealth hurdle (`+9.0%`, `-22.1%` MaxDD in dev window) |
| `ctrl_passive` | `passive_btc_eth` (50/50 spot B&H, 20 bps RT) | Unmanaged crypto beta hurdle (`-2.5%`, `-67.4%` MaxDD in dev window) |
| `ctrl_base_slps` | `htf_trend_only__slps` (Clean 12H Base Anchor, SLPS) | Primary ablation baseline (full trailing exit, zero overlays) |
| `ctrl_base_spot` | `htf_trend_only__long_spot` (Clean 12H Base Anchor, Long Spot) | Spot-only ablation baseline |
| `ctrl_rand_htf` | `matched_random_htf__slps` (`seed=42`, matched trade count, symbol, direction, causal vol tercile, hold duration) | Random timing null for the HTF base anchor |
| `ctrl_rand_ovC` | `overlay_c_random_exit_placebo__slps` (`seed=42`, matched early-exit count on base HTF trades) | Random de-risking null specifically for Overlay C |

### 5.2 Pre-Registered Candidate E Policy Grid (`N_E = 20` Strategy Trials)

| # | Policy ID | Block / Overlay | Arm | Exact Rule Delta vs. Clean HTF Base Anchor |
|---:|---|---|---|---|
| 1 | `e_ovA1_haircut__slps` | Block 1 · Overlay A | `SLPS` | `F_deform` > `p80` without OI flush -> `0.50x` entry notional |
| 2 | `e_ovA2_gate__slps` | Block 1 · Overlay A | `SLPS` | `F_deform` > `p80` without OI flush -> block entry (`0.00x`) until flush/reset |
| 3 | `e_ovA1_haircut__long_spot` | Block 1 · Overlay A | `long_spot` | `F_deform` > `p80` without OI flush -> `0.50x` entry notional (spot-only) |
| 4 | `e_ovB1_lock_k20__slps` | Block 2 · Overlay B | `SLPS` | Cascade Lock (`k1=3.5`, `k2=2.0` ATR bounce separator) |
| 5 | `e_ovB1_lock_k25__slps` | Block 2 · Overlay B | `SLPS` | Cascade Lock (`k1=3.5`, `k2=2.5` ATR bounce separator) |
| 6 | `e_ovB2_staged_k20__slps` | Block 2 · Overlay B | `SLPS` | Cascade Lock (`k2=2.0`) + 3-tranche staged re-entry (`1/3`, `1/3`, `1/3`) |
| 7 | `e_ovB2_staged_k20__long_spot` | Block 2 · Overlay B | `long_spot` | Cascade Lock (`k2=2.0`) + 3-tranche staged re-entry (spot-only) |
| 8 | `e_ovC1_tighten_twoplus__slps` | Block 3 · Overlay C | `SLPS` | `d_v2` opposing `two_plus` (`>=12h` hold) -> 50% partial + `1.25 ATR` trail |
| 9 | `e_ovC2_exit_twoplus__slps` | Block 3 · Overlay C | `SLPS` | `d_v2` opposing `two_plus` (`>=12h` hold) -> 100% exit + regime-reset lock (`base_dir == opposite`) |
| 10 | `e_ovC3_exit_flowcross__slps` | Block 3 · Overlay C | `SLPS` | `d_v2` opposing `flow_group + cross` (ETH/BTC MMD) -> 100% exit + regime-reset lock (`base_dir == opposite`) |
| 11 | `e_ovC1_tighten_twoplus__long_spot` | Block 3 · Overlay C | `long_spot` | `d_v2` opposing `two_plus` -> 50% partial + `1.25 ATR` trail (spot-only) |
| 12 | `e_ovD1_tp20_nobe__slps` | Block 4 · Overlay D | `SLPS` | Partial `f_net(2.0)` (~34%) at `2.0R`, **no BE stop** (`2.5 ATR` trail) |
| 13 | `e_ovD2_tp20_be__slps` | Block 4 · Overlay D | `SLPS` | Partial `f_net(2.0)` (~34%) at `2.0R`, **with BE stop** after TP1 |
| 14 | `e_ovD3_tp15_nobe__slps` | Block 4 · Overlay D | `SLPS` | Partial `f_net(1.5)` (~41%) at `1.5R`, **no BE stop** (`2.5 ATR` trail) |
| 15 | `e_ovD4_tp15_be__slps` | Block 4 · Overlay D | `SLPS` | Partial `f_net(1.5)` (~41%) at `1.5R`, **with BE stop** after TP1 |
| 16 | `e_ovD5_runner30__slps` | Block 4 · Overlay D | `SLPS` | `30%` late-bear macro short runner hedge (`01.06`) until 2-bar `12H` bull flip |
| 17 | `e_combo_AB__slps` | Block 5 · Orthogonal Stack | `SLPS` | Pre-committed A1 (crowding haircut) + B1 (cascade lock `k2=2.0`) |
| 18 | `e_combo_ABC__slps` | Block 5 · Orthogonal Stack | `SLPS` | Pre-committed A1 + B1 (`k2=2.0`) + C1 (`d_v2` partial/tighten) |
| 19 | `e_combo_ABC__slps__friction_2x` | Block 6 · Stress Test | `SLPS` | Policy #18 under **`40 bps` RT** (`10 bps` fee + `10 bps` slippage/side) |
| 20 | `e_combo_ABC__slps__delay_1h` | Block 6 · Stress Test | `SLPS` | Policy #18 under **`+60m` latency** (`model_available_ms = end_ms + 3_600_000`) |

- **Trial Budget Accounting:** `N_E = 20` trials (`<= 24` cap). Cumulative cross-program crypto research audit tracks `N_total_crypto = 68` (`48` closed Candidate D v1+v2 + `20` Candidate E), with `DSR(100)` serving as the conservative promotion floor.

---

## 6. Purged Walk-Forward, Overfitting Gates & Fail-Closed Promotion Criteria

### 6.1 Purged Walk-Forward Stability Audit

Even though all Candidate E parameters are fixed a priori (zero in-sample parameter fitting), selection across `N_E = 20` policies still induces selection bias. We therefore run a deterministic **Purged Walk-Forward Selection Audit** over the `482` post-warmup NYSE closes (`2022-01-31`–`2023-12-29`):
- **4 Chronological Regime Folds:**
  - `F1` (`2022-01-31` – `2022-07-29`): Bear crash / LUNA-3AC deleveraging
  - `F2` (`2022-08-01` – `2023-01-31`): FTX collapse & multi-month bottoming base
  - `F3` (`2023-02-01` – `2023-07-31`): Early bull recovery & SVB bank stress
  - `F4` (`2023-08-01` – `2023-12-29`): Late-summer chop & Q4 ETF breakout
- **Purge & Embargo Gap:** Strictly **`7` calendar days** (`14` `12H` bars, exceeding Overlay A's 7-day funding window and multi-day swing autocorrelation) purged between any training/selection fold boundary and the subsequent OOS fold `F_k`.
- **Walk-Forward Protocol:** For `k = 2, 3, 4`, rank all non-stress policies (`#1–#18`) strictly on folds `F_1 .. F_{k-1}` (minus final `7` purge days) by net Sharpe ratio, then evaluate the selected winner strictly out-of-fold on `F_k` (starting after the embargo). Concatenate OOS fold returns to measure realized walk-forward OOS Sharpe and excess return over `htf_trend_only__slps` and `SPY`.

### 6.2 Statistical Inference & Overfitting Gates (`d_stats.py` Exact Parity)

1. **Paired Circular Moving-Block Bootstrap (`d_stats.paired_block_bootstrap`):**
   - `block_len = 10` NYSE trading days, `n_boot = 5,000`, `seed = 42`, finite-sample `(1 + k) / (B + 1)` p-value floor.
   - Test both `(policy - SPY)` and `(overlay_policy - htf_trend_only)` on NYSE daily log-growth differences (plus secondary UTC 365-day calendar check for `overlay - base`), applying Holm-Bonferroni & Benjamini-Hochberg adjustments preserving the full prespecified family size `m = 18` (all non-stress policies).
2. **CSCV Probability of Backtest Overfitting (`d_stats.compute_cscv_pbo`):**
   - Computed on the `N_E = 20` (and deduplicated non-stress `N = 18`) NYSE-aligned daily return matrix with `n_splits = 8` (`70` symmetric partitions) on **both** `sharpe` and `log_growth` objectives.
   - **Hard Gate:** `PBO < 0.25` (`25%`) on **both** objectives.
3. **Deflated Sharpe Ratio (`d_stats.compute_dsr`):**
   - Computed using measured per-bar trial Sharpe dispersion (`trial_sharpes_annualized = False`), reporting `DSR(20)`, conservative cross-program `DSR(68)`, and **`DSR(100)`**, alongside Lo (2002) autocorrelation-adjusted Sharpe (`sharpe_lo2002_annualized`, `q_lo`, `iid_warning`).
   - **Hard Gate:** **`DSR(100) >= 0.85` (`85%`)**.
4. **Turnover & Cost-Dominance Hygiene (`05.04`):**
   - Verify total round-trip trade count stays in low-turnover HTF territory (`<= 120` trades across 23 months on both assets combined, vs. `671–1,227` in Candidate D v2) and total fees+slippage remain `< 35%` of gross PnL on any winning candidate.
   - Stress test `#19` (`40 bps` RT) and `#20` (`+60m` delay) must remain positive in net return and beat `SPY` & `passive_btc_eth` on risk-adjusted return (Sharpe/Calmar).

### 6.3 Fail-Closed Promotion & Rejection Scorecard

A Candidate E policy is eligible to **propose** a single locked `2024+` holdout evaluation **ONLY IF EVERY GATE BELOW PASSES IN DEVELOPMENT (`2021-12-01`–`2023-12-31`)**:

| # | Mandatory Gate | Pass Threshold | Fail-Closed Action if Missed |
|---|---|---|---|
| 1 | **Minimum Active Sample** | `>= 25` completed HTF base campaigns across `BTC+ETH` AND `>= 10` distinct overlay activations (per-episode for B locks, per-filled/distinct-blocked campaign for A, per-filled event for C/D) | Label **INCONCLUSIVE**; do NOT unlock `2024+` |
| 2 | **Net Excess Wealth vs. SPY** | Terminal equity `> SPY` (`+9.0%`) with positive paired-bootstrap excess log growth and superior or comparable MaxDD (`MaxDD > -35%`); paired-bootstrap CI & Holm/BH `p` reported alongside | **REJECT** |
| 3 | **Beat Passive Crypto & Arm-Matched Random** | Beat `passive_btc_eth` (`-2.5%`, `-67.4%` MaxDD) on both net return and MaxDD, AND beat arm-matched random null (`matched_random_htf__slps` or `matched_random_htf__long_spot`) on BOTH the `seed=42` draw AND the multi-seed median total return (reporting multi-seed percentile & placement diagnostics) | **REJECT** |
| 4 | **Incremental Overlay Value vs. Base Anchor** | Any promoted overlay policy must improve net terminal wealth OR improve Calmar/Sharpe by `>= +0.15` (with `>= 0` net wealth delta or `>= 5 pp` MaxDD reduction without hurting return `> 2 pp`) vs. arm-matched `htf_trend_only` AND (for Overlay C policies `#8–#11, #18`) beat its like-for-like `(arm, A/B stack)` random-exit placebo with achieved/target match ratio `>= 90%` (for `#18`, also beat `e_combo_AB__slps`) | **REJECT OVERLAY** (keep base anchor only or close track) |
| 5 | **CSCV Overfitting Gate** | `CSCV PBO < 25%` (`n_splits = 8`) on both `sharpe` and `log_growth` objectives | **REJECT** |
| 6 | **Deflated Sharpe Gate** | Cross-program `DSR(100) >= 85%` (`N_total_crypto = 68` non-degenerate measured per-bar dispersion, `dispersion_source == "measured"`, fail-closed if prior D returns missing), alongside within-E `DSR(20)` and `DSR(100)` | **REJECT** |
| 7 | **Regime Stability (2022 Bear vs. 2023 Bull)** | `single_year_dominated == False` (`<= 75%` of positive log return from one year); `2022` MaxDD `> -35%` and `2022` return `> -10%` (or beats SPY `-13.6%`); positive net return in `2023`; BOTH global purged walk-forward OOS Sharpe `> 0` AND this policy's own concatenated `F2–F4` OOS Sharpe `> 0` | **REJECT** |
| 8 | **Friction & Latency Survival** | Requires the policy's **own** verified `40 bps` RT and `+60m` delay (`end_ms + 3_600_000`) stress runs beating `SPY` and `passive_btc_eth` in net return & Sharpe. In the frozen 20-trial run, only `#18` (`e_combo_ABC__slps`) carries pre-registered stress runs `#19`/`#20`; policies `#1–#17` fail Gate 8 closed (`no_stress_evidence`) until dedicated stress runs are executed | **REJECT / REQUIRE DEDICATED STRESS** |
| 9 | **Data & Accounting Integrity** | `0` missing funding slots & `0` unresolved missing funding marks (after verified spot-mark fallback on excluded perp days); `0` causal violations (`entry_ms >= end_ms + 300_000`); campaign-level `top5_campaign_share` finite and `<= 0.65` (fail-closed if `None`); `n_base_campaigns <= 120`; `fee_plus_slip_share_of_gross < 0.35` | **HALT / FIX OR REJECT** |

**Explicit Kill-Switch / Closeout Rule:** If **zero** policies pass Gates 1–9 in `2021-12-01`–`2023-12-31`, formally **REJECT and close Candidate E** in development without inspecting or spending the sealed `2024+` holdout—preserving full scientific integrity of the holdout benchmark for future tracks.

---

## 7. Implementation Architecture & Reproducibility Checklist (Next Phase)

When authorized to implement and execute this development study (strictly `end < date(2024, 1, 1)`):
1. Create clean, isolated Candidate E modules under `src/ml_bot/` (`e_bars.py`, `e_overlays.py`, `e_sim.py`, `e_study.py`) importing shared verification/funding/stats primitives from `d_sim.py`, `d_stats.py`, and `d_spy.py` — **zero edits** to frozen Candidate D v1/v2 files.
2. Hash all Candidate E source files plus this frozen registry (`docs/candidate_e_htf_overlay_registry.md`) into the study `manifest.json` alongside pinned archive provenance (`archive_cutoff_ms = 1797569637907`).
3. Unit-test strict causality (perturbing any bar `> t` must leave all signals, states, `F_deform`, `ATR_14`, and overlay flags at `<= t` bit-for-bit identical), missing-day fail-closed behavior (`2022-05-01`, `2022-06-23`, `2022-07-04`, `2023-03-24`, `2023-11-14`), and exact 8h funding settlement before running the `20`-policy study.
4. Publish results to `reports/candidate_e_dev_v1.md` with full Gate 1–9 scorecard, single-overlay ablation deltas, `no_be` vs. `be_stop` comparison, and explicit **PROMOTE-TO-PROPOSAL** or **REJECT** verdict.
