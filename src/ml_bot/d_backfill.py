"""Bounded, resumable daily archive retrieval. One independent session per day."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
import requests

from .d_collect import ROOT, collect_day, report


def one_day(day):
    with requests.Session() as session:
        return list(collect_day(ROOT, session, str(day)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("end", type=date.fromisoformat)
    args = parser.parse_args()
    if not args.start <= args.end < datetime.now(UTC).date():
        parser.error("expected closed UTC dates in ascending order")
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    days = [args.start + timedelta(days=i) for i in range((args.end-args.start).days+1)]
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(one_day, days):
            records.extend(rows)
            print(rows[0]["day"], sum(r["complete"] and not r["error"] for r in rows), flush=True)
    return int(report(ROOT, records, ROOT / f"coverage-{args.start}-{args.end}.csv"))


if __name__ == "__main__":
    raise SystemExit(main())
