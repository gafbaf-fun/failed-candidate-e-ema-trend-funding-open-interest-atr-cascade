from datetime import date
import pytest

from ml_bot.d_events import build, load_day
from ml_bot.d_archive import commit


def test_development_only(tmp_path):
    with pytest.raises(ValueError, match="development"):
        build(tmp_path, date(2023,12,31), date(2024,1,1), 1000)


def test_empty_archive_preserves_missing_grid(tmp_path):
    day = date(2023,1,1)
    table, sources = build(tmp_path, day, day, 1700000000000)
    assert len(table) == 96 and not sources
    assert not table.event.any()
    assert set(table.reason) == {"unavailable"}
    assert not table.duplicated(["symbol","open_ms"]).any()
    assert (table.model_available_ms-table.end_ms == 300000).all()


def test_oi_exact_point_and_archive_cutoff(tmp_path):
    day = date(2023,1,1)
    stamp = 1672531200000
    receipt = stamp + 86400000
    folder = tmp_path / "binance/BTCUSDT/metrics" / str(day)
    rows = [dict(event_ms=t,end_ms=t,oi=10.) for t in (stamp+1500000, stamp+1800000)]
    commit(folder, b'oi', rows, receipt, symbol="BTCUSDT", venue="binance")
    early = list(load_day(tmp_path,"BTCUSDT",day,receipt-1,{}))
    current = list(load_day(tmp_path,"BTCUSDT",day,receipt,{}))
    assert "oi" not in early[0] and current[0]["oi"] == 10.
    assert "oi" not in current[1]


def test_mismatched_reference_is_excluded_and_traced(tmp_path):
    import io
    import zipfile
    day = date(2023,1,1)
    stamp = 1672531200000
    receipt = stamp + 86400000
    folder = tmp_path / "binance/BTCUSDT/perp" / str(day)
    rows = [dict(event_ms=t, end_ms=t+300000, open=2., high=3., low=1., close=2.,
                 volume=10., taker_buy=5.) for t in range(stamp,receipt,300000)]
    commit(folder, b"main", rows, receipt, symbol="BTCUSDT", venue="binance")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("ref.csv", f"{stamp},2,3,1,2,61,0,0,0,30,0,0\n")
    commit(folder / "reference", stream.getvalue(), [rows[0]], receipt)
    diagnostics, sources = {}, {}
    grid = list(load_day(tmp_path,"BTCUSDT",day,receipt,sources,diagnostics))
    assert not sources and len(grid) == 48 and all("volume" not in r for r in grid)
    assert "mismatch" in diagnostics["BTCUSDT/perp/2023-01-01"]["reason"]


def test_publish_replay_and_detect_corruption(tmp_path):
    from ml_bot.d_events import publish
    from ml_bot.d_replay import replay
    day = date(2023,1,1)
    run = publish(tmp_path, day, day, 1700000000000)
    assert replay(tmp_path, run) == 96
    with pytest.raises(FileExistsError):
        publish(tmp_path, day, day, 1700000000000)
    (run / "events.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="output changed"):
        replay(tmp_path, run)


@pytest.mark.parametrize("change", ["source", "count", "summary", "runtime"])
def test_replay_rejects_manifest_omissions_and_edited_summary(tmp_path, change):
    import json
    from ml_bot.d_events import publish
    from ml_bot.d_replay import replay
    day = date(2023,1,1)
    run = publish(tmp_path, day, day, 1700000000000)
    path = run / "manifest.json"
    data = json.loads(path.read_text())
    if change == "source":
        del data["files"]["d_rules.py"]
    elif change == "count":
        data["triggers"] += 1
    elif change == "runtime":
        data["runtime"]["python"] = "wrong"
    else:
        (run / "summary.csv").write_text("edited")
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="source|manifest|summary"):
        replay(tmp_path, run)


def test_future_cutoff_rejected(tmp_path):
    day = date(2023,1,1)
    with pytest.raises(ValueError, match="future archive cutoff"):
        build(tmp_path, day, day, 9999999999999)
