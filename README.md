# Candidate E: BTC and ETH trend following with overlays (failed)

This strategy followed 12-hour trends in BTC and ETH and tested four add-ons meant to improve them. **None of the 18 variants passed all nine pass marks.** The code and results are published so that anyone can check the method.

Do not use this to trade. It places no orders and is not financial advice.

## Signals used

- **EMA trend:** 20- and 60-bar averages on 12-hour candles, with stops set by recent volatility (ATR).
- **Add-on A, funding and open interest:** trade smaller, or not at all, when one side looks crowded.
- **Add-on B, sell-off lock:** stop buying after a fall of more than 3.5 ATR until the price recovers.
- **Add-on C, order flow:** leave early when the [Candidate D](https://github.com/gafbaf-fun/failed-candidate-d-order-flow-open-interest-btc-eth-divergence) signals turn against the trade.
- **Add-on D, profit taking:** close part of a position at a set profit.

## Result

31 January 2022 to 29 December 2023. SPY returned +9.0% over the same period.

**This one is not a simple loss.** Nine of the 18 variants finished ahead of SPY, the best at +24.6%. The plain trend rule with no add-ons made +19.5%. They were rejected because the evidence was too weak:

- The estimated probability that the best variant was picked by luck (PBO) was 74–83%. The limit was 25%.
- After allowing for every variant tried here and in Candidate D, the best variant's deflated Sharpe probability was below 0.1%. The pass mark was 85%.
- The five largest trades made 87% of the best variant's profit. The limit was 65%.
- Leaving early on order flow (add-on C) cost 13 to 31 percentage points of return.

**Ignore the "placebo" rows in the report's first table.** They show gains of 49–72%, but their random exits were accidentally chosen with knowledge of when each trade would end. The [report](reports/candidate_e_dev_v1.md), section 8.2, explains the error and a corrected check. It did not affect the strategies themselves.

- [Rules, written before the run](docs/candidate_e_htf_overlay_registry.md)
- [Report](reports/candidate_e_dev_v1.md)
- [Raw outputs](results/candidate_e_v1)

## Check it yourself

You need Python 3.12 or later on macOS or Linux.

```sh
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m pytest -q
```

To rerun the study, first download the public data. No account is needed. The first command fetches 25 months of daily files, so it takes a while.

```sh
.venv/bin/python -m ml_bot.d_backfill 2021-12-01 2023-12-31
.venv/bin/python -m ml_bot.d_settlements backfill 2021-12 2023-12
.venv/bin/python -m ml_bot.d_spy backfill 2021-12-01 2023-12-31
.venv/bin/python -m ml_bot.d_v2_signals build 2021-12-01 2023-12-31
```

`d_backfill` ends with an error code because 23 symbol-days fail its quality check. That is expected. The last command prints the folder it creates. Put that folder in place of `EVENTS_V2_FOLDER`:

```sh
.venv/bin/python -m ml_bot.e_study EVENTS_V2_FOLDER --d-v1-study-dir results/candidate_d_v1 --d-v2-study-dir results/candidate_d_v2 --out-dir out/e --report-out out/e.md
```

Compare `out/e` with [results/candidate_e_v1](results/candidate_e_v1). The `d_*.py` files and the Candidate D results are copied from the [Candidate D repository](https://github.com/gafbaf-fun/failed-candidate-d-order-flow-open-interest-btc-eth-divergence), because this study builds on them.

## What was checked before publishing

- The study was rerun from this code and the original data on 27 December 2026. All 8,948 result values and all three data files matched exactly. The report's written commentary (sections 7 and 8) was added by hand, so a rerun does not produce it.
- All 380 tests passed in a clean install. One was skipped because it needs the downloaded data. It passed separately with that data.

## Limits

- **You cannot verify the dates from this repository.** It was created on 27 December 2026, after the work was finished. Dates in the documents are the author's own record.
- **The code was tidied after the original runs.** Any code hashes in the saved results refer to earlier versions and will not match these files.
- **Some wording was changed for publication.** Local file paths, internal tool names and references to unpublished work were removed.
- **Failing here does not prove the idea can never work.** The result covers these rules, assets, costs and dates.

Other failed candidates: [B](https://github.com/gafbaf-fun/failed-candidate-b-donchian-breakout-ema-trend-vix-funding), [C](https://github.com/gafbaf-fun/failed-candidate-c-ridge-ml-momentum-volatility-vix-regime), [D](https://github.com/gafbaf-fun/failed-candidate-d-order-flow-open-interest-btc-eth-divergence), [F](https://github.com/gafbaf-fun/failed-candidate-f-ewmac-momentum-vol-of-vol-skew-funding-carry), [G](https://github.com/gafbaf-fun/failed-candidate-g-opening-range-breakout-sweep-reversal-volume-vix).
