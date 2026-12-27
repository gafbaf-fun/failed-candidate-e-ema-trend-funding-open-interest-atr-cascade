"""Candidate D SPY total-return benchmark archive."""
from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yfinance as yf

from .d_archive import ROOT, commit, now_ms, read_snapshot, versions

TZ = ZoneInfo("America/New_York")
DEV_EVAL_CUTOFF_DATE = date(2024, 1, 1)

NYSE_EARLY_CLOSES: frozenset[date] = frozenset({
    # Day after Thanksgiving (Black Friday)
    date(2020, 11, 27),
    date(2021, 11, 26),
    date(2022, 11, 25),
    date(2023, 11, 24),
    date(2024, 11, 29),
    date(2025, 11, 28),
    date(2026, 11, 27),
    date(2027, 11, 26),
    # July 3 early closes
    date(2023, 7, 3),
    date(2024, 7, 3),
    date(2025, 7, 3),
    # Christmas Eve early closes
    date(2020, 12, 24),
    date(2024, 12, 24),
    date(2025, 12, 24),
    date(2026, 12, 24),
})

NYSE_HOLIDAYS: frozenset[date] = frozenset({
    # 2020
    date(2020, 1, 1),
    date(2020, 1, 20),
    date(2020, 2, 17),
    date(2020, 4, 10),
    date(2020, 5, 25),
    date(2020, 7, 3),
    date(2020, 9, 7),
    date(2020, 11, 26),
    date(2020, 12, 25),
    # 2021
    date(2021, 1, 1),
    date(2021, 1, 18),
    date(2021, 2, 15),
    date(2021, 4, 2),
    date(2021, 5, 31),
    date(2021, 7, 5),
    date(2021, 9, 6),
    date(2021, 11, 25),
    date(2021, 12, 24),
    # 2022
    date(2022, 1, 17),
    date(2022, 2, 21),
    date(2022, 4, 15),
    date(2022, 5, 30),
    date(2022, 6, 20),
    date(2022, 7, 4),
    date(2022, 9, 5),
    date(2022, 11, 24),
    date(2022, 12, 26),
    # 2023
    date(2023, 1, 2),
    date(2023, 1, 16),
    date(2023, 2, 20),
    date(2023, 4, 7),
    date(2023, 5, 29),
    date(2023, 6, 19),
    date(2023, 7, 4),
    date(2023, 9, 4),
    date(2023, 11, 23),
    date(2023, 12, 25),
    # 2024
    date(2024, 1, 1),
    date(2024, 1, 15),
    date(2024, 2, 19),
    date(2024, 3, 29),
    date(2024, 5, 27),
    date(2024, 6, 19),
    date(2024, 7, 4),
    date(2024, 9, 2),
    date(2024, 11, 28),
    date(2024, 12, 25),
    # 2025
    date(2025, 1, 1),
    date(2025, 1, 9),
    date(2025, 1, 20),
    date(2025, 2, 17),
    date(2025, 4, 18),
    date(2025, 5, 26),
    date(2025, 6, 19),
    date(2025, 7, 4),
    date(2025, 9, 1),
    date(2025, 11, 27),
    date(2025, 12, 25),
    # 2026
    date(2026, 1, 1),
    date(2026, 1, 19),
    date(2026, 2, 16),
    date(2026, 4, 3),
    date(2026, 5, 25),
    date(2026, 6, 19),
    date(2026, 7, 3),
    date(2026, 9, 7),
    date(2026, 11, 26),
    date(2026, 12, 25),
    # 2027
    date(2027, 1, 1),
    date(2027, 1, 18),
    date(2027, 2, 15),
    date(2027, 3, 26),
    date(2027, 5, 31),
    date(2027, 6, 18),
    date(2027, 7, 5),
    date(2027, 9, 6),
    date(2027, 11, 25),
    date(2027, 12, 24),
})


def _to_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise ValueError(f"invalid date: {value!r}")


def _to_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number")
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite")
    return num


def nyse_close_ms(session_date: date) -> tuple[int, bool]:
    """Return (close_utc_ms, is_early_close) for an NYSE trading session date."""
    session_date = _to_date(session_date)
    if session_date.weekday() >= 5:
        raise ValueError(f"{session_date} is a weekend")
    if session_date in NYSE_HOLIDAYS:
        raise ValueError(f"{session_date} is an NYSE holiday")
    is_early_close = session_date in NYSE_EARLY_CLOSES
    close_hour = 13 if is_early_close else 16
    dt_et = datetime(
        session_date.year,
        session_date.month,
        session_date.day,
        close_hour,
        0,
        0,
        tzinfo=TZ,
    )
    close_utc_ms = int(dt_et.astimezone(UTC).timestamp()) * 1000
    return close_utc_ms, is_early_close


def expected_nyse_sessions(start: date, end: date) -> list[date]:
    """Return all expected NYSE trading sessions in [start, end] for 2020-2027."""
    start_d = _to_date(start)
    end_d = _to_date(end)
    if start_d > end_d:
        raise ValueError("start must be <= end")
    if start_d.year < 2020 or end_d.year > 2027:
        raise ValueError(
            f"NYSE holiday calendar only covers 2020-2027; got [{start_d}, {end_d}]"
        )
    sessions: list[date] = []
    cur = start_d
    while cur <= end_d:
        if cur.weekday() < 5 and cur not in NYSE_HOLIDAYS:
            sessions.append(cur)
        cur += timedelta(days=1)
    return sessions


def _validate_expected_sessions(
    actual_dates: list[date],
    start: date,
    end: date,
    *,
    context: str,
) -> None:
    if not (2020 <= start.year and end.year <= 2027):
        return
    expected = expected_nyse_sessions(start, end)
    if actual_dates != expected:
        missing = sorted(set(expected) - set(actual_dates))
        extra = sorted(set(actual_dates) - set(expected))
        raise ValueError(
            f"{context} for [{start}, {end}] does not match expected NYSE sessions: "
            f"missing={len(missing)} ({[d.isoformat() for d in missing[:5]]}), "
            f"extra={len(extra)} ({[d.isoformat() for d in extra[:5]]})"
        )


def build_spy_total_return(
    rows: list[dict],
    *,
    tol: float = 0.005,
    check_sessions: bool = True,
) -> list[dict]:
    """Normalize SPY OHLC + dividend rows into a DRIP total-return benchmark series."""
    if not rows:
        raise ValueError("rows must be non-empty")
    tol_val = _to_finite_float(tol, "tol")
    if tol_val < 0:
        raise ValueError("tol must be >= 0")

    parsed: list[dict] = []
    dates: list[date] = []
    prev_date: date | None = None
    for idx, row in enumerate(rows):
        d = _to_date(row["date"])
        if prev_date is not None and d <= prev_date:
            raise ValueError(f"dates must be strictly ascending and unique (row {idx}: {d})")
        prev_date = d
        dates.append(d)

        close_ms, is_early = nyse_close_ms(d)
        o = _to_finite_float(row["open"], "open")
        h = _to_finite_float(row["high"], "high")
        l = _to_finite_float(row["low"], "low")
        c = _to_finite_float(row["close"], "close")
        a = _to_finite_float(row["adj_close"], "adj_close")
        div = _to_finite_float(row["dividend"] if "dividend" in row else 0.0, "dividend")

        if o <= 0 or h <= 0 or l <= 0 or c <= 0 or a <= 0:
            raise ValueError(f"OHLC and adj_close must be > 0 on {d}")
        if not (l <= o <= h and l <= c <= h):
            raise ValueError(f"OHLC bounds violated on {d}")
        if div < 0:
            raise ValueError(f"dividend must be >= 0 on {d}")

        parsed.append({
            "date": d.isoformat(),
            "event_ms": close_ms,
            "end_ms": close_ms,
            "is_early_close": is_early,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "adj_close": a,
            "dividend": div,
        })

    if check_sessions:
        _validate_expected_sessions(dates, dates[0], dates[-1], context="SPY session dates")

    close_0 = parsed[0]["close"]
    adj_close_0 = parsed[0]["adj_close"]
    shares = 1.0
    prev_tr = 1.0
    results: list[dict] = []

    for i, row in enumerate(parsed):
        c = row["close"]
        a = row["adj_close"]
        div = row["dividend"]
        if i == 0:
            # Position entered at row 0 close; row 0 ex-dividend is not credited.
            shares = 1.0
            tr_index = 1.0
            adj_tr_index = 1.0
            tr_return = 0.0
        else:
            shares = shares * (1.0 + div / c)
            tr_index = (shares * c) / close_0
            adj_tr_index = a / adj_close_0
            tr_return = tr_index / prev_tr - 1.0
        prev_tr = tr_index

        adj_diff = abs(tr_index - adj_tr_index) / adj_tr_index
        if adj_diff > tol_val:
            raise ValueError(
                f"adj_diff {adj_diff:.6f} > tol {tol_val} on row {i} ({row['date']}); "
                "check for double-counted dividends or mismatched price series"
            )

        results.append({
            **row,
            "shares": shares,
            "tr_index": tr_index,
            "adj_tr_index": adj_tr_index,
            "tr_return": tr_return,
            "adj_diff": adj_diff,
        })

    return results


def fetch_spy_yahoo(
    start: date,
    end: date,
    *,
    today_utc: date | None = None,
) -> tuple[bytes, list[dict], int]:
    """Fetch SPY daily OHLC, Adj Close, and Dividends from Yahoo Finance."""
    if start > end:
        raise ValueError("start must be <= end")
    cutoff_day = today_utc if today_utc is not None else datetime.now(UTC).date()
    df = yf.Ticker("SPY").history(
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        actions=True,
    )

    raw_records: list[dict] = []
    if df is not None and not df.empty:
        for idx, row in df.iterrows():
            d = _to_date(idx)
            if not (start <= d <= end and d < cutoff_day):
                continue
            div_val = row["Dividends"] if "Dividends" in row else row.get("Dividend", 0.0)
            raw_records.append({
                "date": d.isoformat(),
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "adj_close": float(row["Adj Close"]),
                "dividend": float(div_val),
            })

    normalized = build_spy_total_return(raw_records)
    payload = json.dumps(raw_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return payload, normalized, now_ms()


def archive_spy(
    root: Path,
    start: date,
    end: date,
    *,
    refresh: bool = False,
    fetcher=None,
    today_utc: date | None = None,
) -> Path:
    """Commit a versioned SPY total-return snapshot under root/spy/{start}-{end}."""
    if start > end:
        raise ValueError("start must be <= end")
    cutoff_day = today_utc if today_utc is not None else datetime.now(UTC).date()
    if fetcher is None and end >= cutoff_day:
        raise ValueError("end must be a closed UTC date before today")

    folder = root / "spy" / f"{start}-{end}"
    prior = versions(folder)
    if not refresh and prior:
        return prior[-1]

    if fetcher is None:
        if today_utc is not None:
            payload, rows, received = fetch_spy_yahoo(start, end, today_utc=today_utc)
        else:
            payload, rows, received = fetch_spy_yahoo(start, end)
    else:
        payload, rows, received = fetcher(start, end)

    if not rows:
        raise ValueError(f"Fetched SPY rows for [{start}, {end}] are empty")
    _validate_expected_sessions(
        [_to_date(r["date"]) for r in rows],
        start,
        end,
        context="Fetched SPY rows",
    )

    return commit(
        folder,
        payload,
        rows,
        received,
        venue="nyse_arca",
        symbol="SPY",
        contract="etf",
        units="USD",
        interval="1d",
        source="yfinance:SPY",
    )


def _rebase_rows(
    rows: list[dict],
    start: date,
    end: date,
    *,
    tol: float = 0.005,
    check_sessions: bool = True,
) -> list[dict]:
    """Filter snapshot rows to [start, end] and re-base TR indices and shares to 1.0."""
    tol_val = _to_finite_float(tol, "tol")
    if tol_val < 0:
        raise ValueError("tol must be >= 0")

    start_s = start.isoformat()
    end_s = end.isoformat()
    filtered = [r for r in rows if start_s <= r["date"] <= end_s]
    if not filtered:
        raise FileNotFoundError(f"No rows in snapshot cover [{start}, {end}]")

    if check_sessions:
        _validate_expected_sessions(
            [_to_date(r["date"]) for r in filtered],
            start,
            end,
            context="Snapshot coverage",
        )

    base_close = _to_finite_float(filtered[0]["close"], "close")
    base_adj_close = _to_finite_float(filtered[0]["adj_close"], "adj_close")
    if base_close <= 0 or base_adj_close <= 0:
        raise ValueError(f"close and adj_close must be > 0 on {filtered[0]['date']}")
    shares = 1.0
    prev_tr = 1.0
    results: list[dict] = []

    for i, r in enumerate(filtered):
        c = _to_finite_float(r["close"], "close")
        a = _to_finite_float(r["adj_close"], "adj_close")
        div = _to_finite_float(r.get("dividend", 0.0), "dividend")
        if c <= 0 or a <= 0:
            raise ValueError(f"close and adj_close must be > 0 on {r['date']}")
        if i == 0:
            shares = 1.0
            tr_index = 1.0
            adj_tr_index = 1.0
            tr_return = 0.0
        else:
            shares = shares * (1.0 + div / c)
            tr_index = (shares * c) / base_close
            adj_tr_index = a / base_adj_close
            tr_return = tr_index / prev_tr - 1.0
        prev_tr = tr_index
        adj_diff = abs(tr_index - adj_tr_index) / adj_tr_index
        if not math.isfinite(adj_diff) or adj_diff > tol_val:
            raise ValueError(
                f"adj_diff {adj_diff:.6f} > tol {tol_val} on row {i} ({r['date']}); "
                "check for corrupted or double-counted snapshot"
            )

        results.append({
            "date": r["date"],
            "event_ms": int(r["event_ms"]),
            "end_ms": int(r["end_ms"]),
            "is_early_close": bool(r["is_early_close"]),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": c,
            "adj_close": a,
            "dividend": div,
            "shares": shares,
            "tr_index": tr_index,
            "adj_tr_index": adj_tr_index,
            "tr_return": tr_return,
            "adj_diff": adj_diff,
        })

    return results


def _select_snapshot(spy_root: Path, start: date, end: date, cutoff_ms: int) -> tuple[Path, str]:
    exact_folder = spy_root / f"{start}-{end}"
    if exact_folder.is_dir():
        exact_vers = versions(exact_folder, cutoff_ms)
        if exact_vers:
            return exact_vers[-1], "exact"

    candidates: list[tuple[int, int, Path]] = []
    if spy_root.is_dir():
        for p in sorted(spy_root.iterdir()):
            if not p.is_dir() or len(p.name) != 21 or p.name[10] != "-":
                continue
            try:
                p_start = date.fromisoformat(p.name[:10])
                p_end = date.fromisoformat(p.name[11:])
            except ValueError:
                continue
            if p_start <= start and p_end >= end:
                vers = versions(p, cutoff_ms)
                if vers:
                    latest = vers[-1]
                    candidates.append(((p_end - p_start).days, -int(latest.name), latest))

    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2], "superset"

    raise FileNotFoundError(f"No snapshot covering [{start}, {end}] at cutoff {cutoff_ms}")


def load_spy(
    root: Path,
    start: date,
    end: date,
    cutoff_ms: int,
    *,
    allow_eval: bool = False,
    tol: float = 0.005,
) -> tuple[list[dict], dict]:
    """Load an as-of pinned SPY total-return slice with provenance metadata."""
    if start > end:
        raise ValueError("start must be <= end")
    if not allow_eval and end >= DEV_EVAL_CUTOFF_DATE:
        raise ValueError("only development dates through 2023 permitted without allow_eval")
    if type(cutoff_ms) is not int or not (0 <= cutoff_ms <= now_ms()):
        raise ValueError("cutoff_ms must be int and 0 <= cutoff_ms <= now_ms()")

    snapshot_path, match_kind = _select_snapshot(root / "spy", start, end, cutoff_ms)
    rows = read_snapshot(snapshot_path)
    rebased = _rebase_rows(rows, start, end, tol=tol)
    manifest = json.loads((snapshot_path / "manifest.json").read_text())
    provenance = {
        "snapshot_path": str(snapshot_path),
        "folder": str(snapshot_path.parent),
        "match": match_kind,
        "received_ms": int(snapshot_path.name),
        "cutoff_ms": cutoff_ms,
        "source": manifest.get("source"),
        "payload_hash": manifest["payload_hash"],
        "parquet_hash": manifest["parquet_hash"],
        "count": len(rebased),
        "start": rebased[0]["date"],
        "end": rebased[-1]["date"],
    }
    return rebased, provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)

    backfill_p = subparsers.add_parser("backfill", help="Fetch and archive SPY benchmark range")
    backfill_p.add_argument("start", type=date.fromisoformat)
    backfill_p.add_argument("end", type=date.fromisoformat)
    backfill_p.add_argument("--refresh", action="store_true")
    backfill_p.add_argument("--root", type=Path, default=ROOT)

    audit_p = subparsers.add_parser("audit", help="Load and audit archived SPY benchmark slice")
    audit_p.add_argument("start", type=date.fromisoformat)
    audit_p.add_argument("end", type=date.fromisoformat)
    audit_p.add_argument("--cutoff", type=int, default=None)
    audit_p.add_argument("--allow-eval", action="store_true")
    audit_p.add_argument("--root", type=Path, default=ROOT)

    args = parser.parse_args(argv)
    if args.action == "backfill":
        snapshot_path = archive_spy(args.root, args.start, args.end, refresh=args.refresh)
        rows = read_snapshot(snapshot_path)
        print(
            f"backfill ok: snapshot={snapshot_path} count={len(rows)} "
            f"range={rows[0]['date']}..{rows[-1]['date']}"
        )
        return 0

    cutoff_ms = now_ms() if args.cutoff is None else args.cutoff
    rows, prov = load_spy(
        args.root,
        args.start,
        args.end,
        cutoff_ms,
        allow_eval=args.allow_eval,
    )
    max_diff = max(r["adj_diff"] for r in rows)
    print(
        f"audit ok: count={len(rows)} range={prov['start']}..{prov['end']} "
        f"match={prov['match']} received_ms={prov['received_ms']} "
        f"tr_index={rows[-1]['tr_index']:.6f} max_adj_diff={max_diff:.6f} "
        f"payload_hash={prov['payload_hash']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
