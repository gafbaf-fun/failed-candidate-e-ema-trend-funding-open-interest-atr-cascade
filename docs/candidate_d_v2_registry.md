# Candidate D v2 Development Registry · 2026-12-17

This registry freezes **Candidate D v2** signal rules, confirmation window, conditioning filters, execution parameters, controls, and cumulative trial accounting **before** any v2 returns are computed. Candidate D v1 files (`docs/candidate_d_registry.md`, `d_features.py`, `d_rules.py`, `d_events.py`) remain untouched for full historical reproducibility.

## Scope, Firewall, and Cumulative Trial Budget

- **Development window:** `2021-12-01` through `2023-12-31` UTC (`ETHUSDT` metrics start `2021-12-01`). Warmup = first 60 days (`2,880` half-hour slots). Portfolio contest aligns strictly to the identical `482` NYSE closes (`2022-01-31 21:00 UTC` through `2023-12-29 21:00 UTC`) used in v1.
- **Frozen evaluation firewall:** `2024-01-01` onward remains **strictly sealed and untouched** in code (`end < date(2024, 1, 1)`).
- **Cumulative trial count:** v1 spent `N_v1 = 24` strategy trials. v2 pre-registers `N_v2 = 24` strategy policies below. All DSR and CSCV PBO selection gates evaluate BOTH v2 alone (`N = 24`) and the **cumulative v1 + v2 return matrix (`N_cumulative = 48`)**, plus `DSR(100) >= 85%`.

## Why v2 Changes Four Structural Rules (Derived Without Return Peeking)

1. **Non-empty candle-proxy `absorption`:** v1's 5-way p90/p25 conjunction fired `0 / 67,296` times. v2 uses top-quartile volume (`> p75`) and top-quartile one-sided perp flow (`|perp_flow| > p75`) paired with non-breakthrough price response (`move4 >= -p50` for bullish absorption under heavy selling; `move4 <= +p50` for bearish absorption under heavy buying) within `0.5%` of the 48-bar extreme and a close strictly inside the prior 48-bar range.
2. **2-hour causal confirmation window (`W = 4` half-hour bars):** v1 required exact same-bar coincidence, producing only `38` joint `two_plus` episodes (`< 100` minimum) and `0` triples. In v2, each voting group (`flow_group`, `positioning`, `cross`) carries a strictly causal 4-bar active window `[t-3, t]`:
   - Any `unavailable` bar in `[t-3, t]` makes the windowed group `unavailable`.
   - Any `conflicted` bar OR opposing `long` and `short` readings within `[t-3, t]` makes the windowed group `conflicted`.
   - Otherwise, a unidirectional reading within `[t-3, t]` stays active for that group.
3. **Both buildup and release inside `positioning`:** `buildup` (`oi4 > p75`, `|move4| <= p50`, directional against move) and `release` (`oi4 < -p75`, `|move4| > p75`, directional with move) merge into the single `positioning` vote (capped at 1 vote; opposing readings yield `conflicted`), allowing both Grains' pre-release compression and Astro's unwind to vote without double-counting.
4. **Top-quartile (`p75`) flow & OI thresholds + explicit conditioning tags:** `flow` uses `q_flow_75` (`|spot_flow - perp_flow|` 75th percentile over prior 2,880 slots, strictly `shift(1)`). Every row also records strictly causal conditioning tags (carrying **zero extra votes**):
   - `in_favorable_half`: `close < midpoint(prior_low, prior_high)` for long; `close > midpoint` for short.
   - `htf_aligned`: `close > htf_sma_336` (7-day prior SMA, strictly `shift(1)`) for long; `close < htf_sma_336` for short.
   - `funding_favorable`: latest realized Binance 8h funding rate with `slot_ms <= open_ms` (and age `<= 16h`) is `<= 0` for long or `>= 0` for short (non-crowded side).

## Execution & Cost Assumptions (Identical to v1)

- `$100,000` initial capital, shared BTCUSDT + ETHUSDT ledger, `0%` cash yield, `50%` per-asset cap, `1.0x` max gross leverage, max 1 open position per asset, no pyramiding, `model_available_ms = end_ms + 300_000`.
- Base friction: `5 bps` fee + `5 bps` slippage per side (`20 bps` round-trip); doubled stress `40 bps` RT; delayed entry stress `+30m`.
- Actual realized signed Binance USD-M 8h funding on all perp legs; `0` funding on spot legs; terminal liquidation costs at `2023-12-29 21:00 UTC`.

## Pre-Registered v2 Policy Grid (`N_v2 = 24`, `N_cumulative = 48`)

1. **Core confirmation (`follow`, 24h, 6 policies):**
   - `v2_single__slps`, `v2_two_plus__slps`, `v2_triple__slps`, `v2_any__slps`
   - `v2_single__long_spot`, `v2_two_plus__long_spot`
2. **Conditioned confirmation (`follow`, 24h, 7 policies):**
   - `v2_two_plus_loc__slps` (favorable range half)
   - `v2_two_plus_htf__slps` (7d HTF trend aligned)
   - `v2_two_plus_htf__long_spot` (long spot + 7d HTF trend)
   - `v2_two_plus_loc_htf__slps` (location + HTF trend)
   - `v2_two_plus_funding__slps` (non-crowded funding)
   - `v2_any_htf__slps`, `v2_any_htf__long_spot`
3. **Lower-turnover 72h hold (`follow`, 5 policies):**
   - `v2_two_plus_72h__slps`, `v2_two_plus_72h__long_spot`
   - `v2_two_plus_htf_72h__slps`, `v2_two_plus_htf_72h__long_spot`
   - `v2_any_htf_72h__long_spot`
4. **Contrarian / Fade hypothesis (`fade`: inverted direction on identical v2 signals, `SLPS`, 4 policies):**
   - `v2_fade_single_24h__slps`, `v2_fade_two_plus_24h__slps`, `v2_fade_two_plus_72h__slps`, `v2_fade_two_plus_htf_24h__slps`
5. **Friction & delay stresses on `v2_two_plus_htf__slps` (2 policies):**
   - `v2_two_plus_htf__slps__friction_2x` (`40 bps` RT)
   - `v2_two_plus_htf__slps__delay_30m` (`+30m` latency)

## Mandatory Controls & Ablations (Tracked Outside `N_v2`)

- `spy_buy_hold` (verified DRIP total return)
- `passive_btc_eth` (50/50 spot buy-and-hold)
- `htf_trend_only__long_spot` & `htf_trend_only__slps` (pure 7-day SMA trend-following ablation — mandatory check that any order-flow + HTF gain beats the trend filter alone!)
- `matched_random_v2_two_plus_slps` (matched to realized `v2_two_plus__slps` trades, 24h non-overlap, no replacement)

## Promotion Gate (Required Before Ever Considering 2024+ Holdout)

A v2 policy is eligible to propose for a frozen `2024+` evaluation ONLY if ALL of the following hold in `2021-12`–`2023-12` development:
1. `>= 100` independent joint episodes in its primary bucket.
2. Positive net excess terminal wealth vs. **SPY**, vs. **`passive_btc_eth`**, vs. **matched random**, AND (if HTF-conditioned) vs. **`htf_trend_only`**.
3. `two_plus` beats `single` on per-trade net expectancy (not merely by staying in cash).
4. Cumulative `CSCV PBO < 25%` (`N_cumulative = 48`) and `DSR(100) >= 85%`.
5. No single-year dominance (positive or defensible behavior across both 2022 bear and 2023 bull regimes, verified across quarterly slices).
