"""Build a development-only, return-free decision table from a pinned local archive."""
import argparse
import json
import os
import platform
import pyarrow
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .d_archive import ROOT, SYMBOLS, digest, now_ms, read_snapshot, versions, sync_directory
from .d_collect import verify_half_hours
from .d_rules import events
from .d_coverage import coverage

STEP = 1800000
FIELDS = ["high", "low", "close", "volume", "delta", "spot_volume", "spot_delta", "oi"]


def provenance(path, raw_hash):
    manifest = json.loads((path / "manifest.json").read_text())
    return dict(received_ms=int(path.name), url=manifest.get("source"),
                payload_hash=raw_hash, parquet_hash=manifest["parquet_hash"])


def load_day(root, symbol, day, cutoff, sources, diagnostics=None):
    from .d_bars import aggregate
    start = int(datetime.combine(day, datetime.min.time(), UTC).timestamp()) * 1000
    data = {}
    if diagnostics is None:
        diagnostics = {}
    for kind in ("spot", "perp", "metrics"):
        folder = root / "binance" / symbol / kind / str(day)
        key = f"{symbol}/{kind}/{day}"
        selected = versions(folder, cutoff)
        if not selected:
            diagnostics[key] = "no snapshot at cutoff"
            continue
        path = selected[-1]
        rows = read_snapshot(path)
        if any(r["symbol"] != symbol or r["venue"] != "binance" or
               not start <= r["event_ms"] < start + 86400000 for r in rows):
            raise ValueError(f"wrong source {path}")
        stats = coverage(rows, str(day))
        if kind == "metrics":
            diagnostics[key] = stats
            if stats["duplicates"] or stats["invalid"]:
                raise ValueError(f"bad OI grid {key}")
        if kind != "metrics":
            refs = versions(folder / "reference", cutoff)
            if not refs or not stats["complete"]:
                diagnostics[key] = "missing reference or incomplete candles"
                continue
            ref = refs[-1]
            ref_hash = read_snapshot(ref)[0]["payload_hash"]
            try:
                verify_half_hours(rows, (ref / "raw").read_bytes(), str(day))
            except (ValueError, KeyError, IndexError) as exc:
                diagnostics[key] = dict(reason=str(exc), reference=ref_hash, main=rows[0]["payload_hash"])
                # A checked source disagreement excludes the entire candle day.
                continue
            sources[str(ref.relative_to(root))] = provenance(ref, ref_hash)
        sources[str(path.relative_to(root))] = provenance(path, rows[0]["payload_hash"])
        data[kind] = {r["event_ms"]: r for r in rows}
    for stamp in range(start, start + 86400000, STEP):
        record = {"open_ms": stamp}
        for kind in ("perp", "spot"):
            mapping = data.get(kind, {})
            bars = [mapping[t] for t in range(stamp, stamp+STEP, 300000) if t in mapping]
            bar = aggregate(bars, stamp)
            if bar:
                if kind == "perp":
                    record.update({k: bar[k] for k in FIELDS[:5]})
                else:
                    record.update(spot_volume=bar["volume"], spot_delta=bar["delta"])
        # Use the last point strictly before close. No fill from a previous sample.
        sample = data.get("metrics", {}).get(stamp+STEP-300000)
        if sample and sample["oi"] > 0:
            record["oi"] = sample["oi"]
        yield record


def build(root, start, end, cutoff, diagnostics=None):
    from .d_features import features
    if type(cutoff) is not int or not 0 <= cutoff <= now_ms():
        raise ValueError("invalid or future archive cutoff")
    if not start <= end < date(2024, 1, 1):
        raise ValueError("only development dates through 2023 permitted")
    sources, frames = {}, {}
    for symbol in SYMBOLS:
        rows = [row for i in range((end-start).days+1)
                for row in load_day(root, symbol, start+timedelta(days=i), cutoff, sources, diagnostics)]
        frame = pd.DataFrame(rows).set_index("open_ms").reindex(columns=FIELDS)
        computed = features(frame)
        thresholds = ["q_flow", "q_sell", "q_volume", "q_move", "q_small", "q_oi"]
        computed.loc[computed.index[:2880], thresholds] = float("nan")
        frames[symbol] = computed
    tables = []
    for symbol, peer in (SYMBOLS, SYMBOLS[::-1]):
        table = pd.DataFrame(events(frames[symbol], frames[peer]))
        table["symbol"] = symbol
        table["two_plus"] = table["votes"] >= 2
        table["model_available_ms"] = table["end_ms"] + 300000
        tables.append(table)
    return pd.concat(tables, ignore_index=True).sort_values(["open_ms","symbol"]), sources


def source_hashes():
    files = [Path(__file__).with_name(f"d_{name}.py") for name in
             ("bars", "features", "rules", "votes", "events", "collect", "archive", "binance", "coverage", "validate", "replay")]
    registry = Path(__file__).resolve().parents[2] / "docs/candidate_d_registry.md"
    return {p.name: digest(p.read_bytes()) for p in [*files, registry]}


def summary(table):
    return table.groupby(["symbol","reason"]).size().rename("count").to_csv()


def metadata(table, start, end, cutoff, hashes, sources, diagnostics, output_hash):
    return dict(start=str(start), end=str(end), archive_cutoff_ms=cutoff, files=hashes,
                    cutoff_utc=datetime.fromtimestamp(cutoff/1000, UTC).isoformat(),
                    missing_snapshots=sum(v == "no snapshot at cutoff" for v in diagnostics.values()),
                    historical_availability="modeled, not observed", warmup_slots=2880,
                    first_possible_open=str(start+timedelta(days=60)), diagnostics=diagnostics,
                    runtime=dict(python=platform.python_version(), pandas=pd.__version__, pyarrow=pyarrow.__version__),
                    unavailable_by_group={k:int((table[k]=="unavailable").sum()) for k in ("flow_group","positioning","cross")},
                    inputs=sources, output_hash=output_hash, rows=len(table),
                    triggers=int(table.event.sum()), buckets=table.bucket.value_counts().to_dict())


def publish(root, start, end, cutoff):
    from .d_validate import validate
    hashes = source_hashes()
    diagnostics = {}
    table, sources = build(root, start, end, cutoff, diagnostics)
    validate(table, start, end)
    folder = root / "events"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = folder / f"{start}-{end}-{cutoff}"
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        output = stage / "events.parquet"
        table.to_parquet(output, index=False)
        meta = metadata(table, start, end, cutoff, hashes, sources, diagnostics, digest(output.read_bytes()))
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
        (stage / "summary.csv").write_text(summary(table))
        for path in stage.iterdir():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
        sync_directory(stage)
        os.rename(stage, target)
        sync_directory(folder)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("end", type=date.fromisoformat)
    parser.add_argument("--cutoff", type=int, default=now_ms())
    args = parser.parse_args()
    print(publish(ROOT, args.start, args.end, args.cutoff))
