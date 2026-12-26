from datetime import datetime

import numpy as np
import pytest

from leak_locator.nightflow import detect
from leak_locator.records import RecordError, Records, load_records, nightly, timeline


def make(days=4, sensors=("A", "B")):
    times = timeline(datetime(2026, 1, 1), days)
    rng = np.random.default_rng(0)
    return Records(times, np.full(len(times), 2.0), 50 + rng.normal(0, 0.1, len(times)),
                   list(sensors), 40 + rng.normal(0, 0.1, (len(times), len(sensors))))


def test_csv_round_trip_keeps_gaps(tmp_path):
    rec = make(1)
    rec.pressure[3, 1] = np.nan
    rec.save(tmp_path / "l.csv")
    back = load_records(tmp_path / "l.csv")
    assert back.times == rec.times and back.sensors == rec.sensors
    np.testing.assert_allclose(back.pressure, rec.pressure, atol=0.0051)


@pytest.mark.parametrize("text, message", [
    ("", "empty"),
    ("time,flow\n1,2\n", "first columns"),
    ("timestamp,inflow_lps,inlet_m,A,A\n2026-01-01T00:00,1,1,1,1\n", "twice"),
    ("timestamp,inflow_lps,inlet_m\n2026-01-01T00:00,1\n", "line 2"),
    ("timestamp,inflow_lps,inlet_m\n2026-01-01T00:00,x,1\n", "line 2"),
    ("timestamp,inflow_lps,inlet_m\n2026-01-01T00:00,inf,1\n", "infinite"),
])
def test_bad_csv_is_explained(tmp_path, text, message):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(RecordError, match=message):
        load_records(path)


def test_supply_pressure_changes_cancel():
    rec = make()
    before = nightly(rec).drop
    lift = np.repeat([0, 3, -2, 5], 96)
    rec.inlet_pressure = rec.inlet_pressure + lift
    rec.pressure = rec.pressure + lift[:, None]
    np.testing.assert_allclose(nightly(rec).drop, before, atol=1e-9)


def test_frozen_logger_is_dropped_and_gappy_night_skipped():
    rec = make()
    rec.pressure[:, 0] = 41.0
    rec.pressure[96 + 8:96 + 14, 1] = np.nan  # 6 of the 8 quiet samples of night 2
    nights = nightly(rec)
    assert nights.sensors == ["B"]
    assert nights.dates == ["2026-01-01", "2026-01-03", "2026-01-04"]
    assert len(nights.warnings) == 2


def test_step_is_found_with_size_and_date():
    x = 2.4 + np.random.default_rng(1).normal(0, 0.1, 30)
    x[20:] += 1.0
    r = detect(x)
    assert r.detected and r.onset_night == 20 and r.alarm_night in (20, 21)
    assert abs(r.leak_lps - 1.0) < 3 * r.leak_se_lps + 1e-9
    assert r.m3_per_day == pytest.approx(r.leak_lps * 86.4)


def test_small_leak_is_found_by_accumulation():
    x = 2.4 + np.random.default_rng(3).normal(0, 0.1, 50)
    x[20:] += 0.15  # 1.5 sigma: no single night stands out
    r = detect(x)
    assert r.detected and r.alarm_night > 21


def test_a_drop_in_night_flow_is_not_a_leak():
    x = 2.4 + np.random.default_rng(1).normal(0, 0.1, 30)
    x[20:] -= 1.0
    assert not detect(x).detected


def test_false_alarms_are_rare():
    rng = np.random.default_rng(0)
    alarms = sum(detect(rng.normal(2.4, 0.1, 44)).detected for _ in range(1000))
    assert alarms / 1000 < 0.08


def test_too_little_history_is_refused():
    with pytest.raises(ValueError, match="more than 14"):
        detect(np.ones(14))
