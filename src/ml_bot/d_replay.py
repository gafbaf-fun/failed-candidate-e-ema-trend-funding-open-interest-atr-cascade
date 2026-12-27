"""Verify a Candidate D event run by rebuilding it offline from the recorded cutoff."""
import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from .d_archive import ROOT, digest
from .d_events import build, metadata, source_hashes, summary


def replay(root, folder):
    from .d_validate import validate
    manifest = json.loads((folder / "manifest.json").read_text())
    hashes = source_hashes()
    if manifest.get("files") != hashes:
        raise ValueError("source set or source hash changed")
    output = folder / "events.parquet"
    if digest(output.read_bytes()) != manifest["output_hash"]:
        raise ValueError("event output changed")
    start, end = (date.fromisoformat(manifest[k]) for k in ("start", "end"))
    table = pd.read_parquet(output)
    validate(table, start, end)
    diagnostics = {}
    rebuilt, inputs = build(root, start, end, manifest["archive_cutoff_ms"], diagnostics)
    if inputs != manifest["inputs"] or diagnostics != manifest["diagnostics"]:
        raise ValueError("archive versions or source exclusions changed")
    pd.testing.assert_frame_equal(table, rebuilt.reset_index(drop=True), check_exact=True)
    expected = metadata(rebuilt, start, end, manifest["archive_cutoff_ms"], hashes, inputs,
                        diagnostics, digest(output.read_bytes()))
    if manifest != expected:
        raise ValueError("manifest or runtime mismatch")
    if (folder / "summary.csv").read_bytes() != summary(rebuilt).encode():
        raise ValueError("summary mismatch")
    return len(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(f"Verified {replay(ROOT, args.run)} decision rows")
