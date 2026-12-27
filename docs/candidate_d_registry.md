# Candidate D core pilot v1 · 2026-12-12

This development specification covers Binance BTCUSDT and ETHUSDT through December 2023 only. It fixes signal tags before strategy returns are computed. The initial run covers October through December 2023, including 60 days of warmup. It tests data flow and eligibility. No selection or performance inference is permitted from this pilot.

## Information available

Use half-open UTC half-hours, six contiguous five-minute spot and USD-M perpetual candles, and the open-interest sample five minutes before close in base units. Require daily archive integrity and independent 30-minute candle agreement. Exclude a candle day without that check. Keep missing slots and failed decisions. A missing exact OI sample stays missing. The data snapshot cutoff selects local file versions. Historical publication times are unknown. The modeled availability time is five minutes after bar close. This is a provisional latency assumption for historical reconstruction. No trade is simulated.

## Thresholds and tags

Use perpetual prices and volume unless stated. The prior range spans 48 completed bars excluding this bar. Over the four bars ending here, divide summed signed volume by summed volume separately for each market. Signed volume equals twice taker-buy volume less total volume. Compute relative close and OI changes over the same four intervals using five consecutive observations. Zero denominators are unavailable.

Use linear quantiles over the preceding 2,880 slots with at least 2,736 valid values per statistic. Exclude the current observation. Require 2,880 elapsed slots before eligibility. Large means strictly above the 90th percentile of the corresponding absolute statistic. Small means at or below the 25th percentile of absolute price change. These are rolling historical thresholds with fixed parameters. No full-sample fitting.

* Flow is long when normalized spot flow is positive and exceeds perpetual flow by a large spread. Reverse for short.
* Absorption is long when normalized perpetual selling is large, four-bar volume exceeds its 90th percentile, absolute price change is small, the low is at most 0.1% above the prior low or sweeps below it, and the close is strictly inside the range. Mirror at the high for short.
* Buildup requires a large OI increase and small nonzero price change. A decline flags long buildup and a rise flags short buildup. Release requires a large OI decline with a large price move in the signal direction. Only release votes. Record agreement with any same-side buildup in the previous four bars separately, requiring all four observable. Never backdate a release.
* A cross-asset long requires a strict downside sweep and close inside while the peer holds its own prior low. Mirror at the high. Attribute the vote only to the sweeping asset. Opposite sweeps at the same timestamp remain separate asset observations and must be clustered by timestamp for later inference.

## Votes and inclusion

Flow and absorption share one vote. Release and cross-asset divergence supply one each. Any missing input group makes the combined state unavailable. Otherwise opposing directions make it conflicted. Neutral groups abstain. Preserve neutral, conflict and unavailable rows. A directional group tuple creates one event on change. An unchanged tuple is suppressed. Re-entry after a neutral, unavailable or conflicted row is allowed. Pair and triple form the two-plus comparison bucket. Keep individual tags even on rejected rows.

Store rule and source hashes with each run. Run a new version for any rule change. The extended liquidation panel, position management, benchmark and portfolio evaluation remain separate. No orders or capital allocation.

The pilot clock starts at 2023-10-01 00:00 UTC. The first potentially eligible bar opens at 2023-11-30 00:00 UTC and closes at 00:30 UTC. The final bar ends at 2024-01-01 00:00 UTC. Local receipt cutoffs are recorded in each manifest. Keep the same cutoff for reproduction. Overlapping compression and release windows, shared price inputs in absorption and divergence, and events on vote downgrades can create dependence. Account for these before interpreting event counts or estimating uncertainty.

## Source exclusions and replay

A missing candle reference, incomplete grid or disagreement with independent half-hour values excludes only the affected symbol, stream and UTC day. Preserve the clock and leave missing values unavailable without imputation. Missing OI samples invalidate the affected observations. Duplicate or off-grid OI, unreadable ZIP containers, wrong source identities and failed local checksums stop publication until repaired. Replay requires the full registered source set, the recorded runtime versions, exact input vintages and matching event and summary outputs.
