"""Logger data: inlet flow, inlet pressure and a few pressure loggers on a shared clock."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


class RecordError(ValueError):
    """The logger file cannot be used."""


@dataclass
class Records:
    times: list[datetime]
    inflow_lps: np.ndarray  # (T,)
    inlet_pressure: np.ndarray  # (T,) m
    sensors: list[str]  # junction ids
    pressure: np.ndarray  # (T, S) m, NaN where missing

    def save(self, path: str | Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "inflow_lps", "inlet_m", *self.sensors])
            for k, t in enumerate(self.times):
                values = [self.inflow_lps[k], self.inlet_pressure[k], *self.pressure[k]]
                writer.writerow([t.isoformat(timespec="minutes"),
                                 *("" if math.isnan(v) else f"{v:.2f}" for v in values)])


def load_records(path: str | Path) -> Records:
    """Read ``timestamp, inflow_lps, inlet_m, <junction>, <junction>, ...``.

    Empty cells are treated as missing samples.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.reader(fh) if r]
    if len(rows) < 2:
        raise RecordError("the logger file is empty")
    header = [h.strip() for h in rows[0]]
    if header[:3] != ["timestamp", "inflow_lps", "inlet_m"]:
        raise RecordError("the first columns must be timestamp, inflow_lps, inlet_m")
    sensors = header[3:]
    if len(set(sensors)) != len(sensors):
        raise RecordError("a logger column appears twice")
    times, values = [], []
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise RecordError(f"line {number}: expected {len(header)} columns, found {len(row)}")
        try:
            times.append(datetime.fromisoformat(row[0].strip()))
            values.append([float(v) if v.strip() else math.nan for v in row[1:]])
        except ValueError as exc:
            raise RecordError(f"line {number}: {exc}") from exc
    data = np.array(values)
    if np.isinf(data).any():
        raise RecordError("infinite values are not allowed")
    return Records(times, data[:, 0], data[:, 1], sensors, data[:, 2:])


@dataclass
class Nights:
    """One row per usable night: averages over the quiet hours."""

    dates: list[str]
    inflow_lps: np.ndarray  # (N,)
    drop: np.ndarray  # (N, S) logger pressure minus inlet pressure, m
    sensors: list[str]
    warnings: list[str]


def nightly(records: Records, start_hour: float = 2.0, end_hour: float = 4.0) -> Nights:
    """Average the quiet hours of each night.

    Pressures are taken relative to the inlet, so a change in supply pressure does not look
    like a leak. Unknown logger offsets and elevations cancel later, when nights are compared.
    """
    if not 0 <= start_hour < end_hour <= 24:
        raise RecordError("the night window must satisfy 0 <= start < end <= 24")
    hour = np.array([t.hour + t.minute / 60 for t in records.times])
    window = (hour >= start_hour) & (hour < end_hour)
    if not window.any():
        raise RecordError("no samples inside the night window")
    groups: dict[str, list[int]] = {}
    for k in np.flatnonzero(window):
        groups.setdefault(records.times[k].date().isoformat(), []).append(int(k))
    expected = float(np.median([len(g) for g in groups.values()]))
    warnings: list[str] = []

    keep = []
    for s, name in enumerate(records.sensors):
        inside = records.pressure[window, s]
        inside = inside[~np.isnan(inside)]
        if len(inside) < 2 or np.ptp(inside) < 1e-6:
            warnings.append(f"logger {name} ignored: no data or frozen at one value")
        else:
            keep.append(s)
    pressure = records.pressure[:, keep]

    dates, inflow, drop = [], [], []
    for date in sorted(groups):
        idx = np.array(groups[date])
        relative = pressure[idx] - records.inlet_pressure[idx, None]
        flow_ok = ~np.isnan(records.inflow_lps[idx])
        counts = (~np.isnan(relative)).sum(axis=0)
        if flow_ok.sum() < expected / 2 or (len(keep) and counts.min() < expected / 2):
            warnings.append(f"night {date} skipped: too many missing samples")
            continue
        dates.append(date)
        inflow.append(records.inflow_lps[idx][flow_ok].mean())
        drop.append(np.nanmean(relative, axis=0) if len(keep) else np.zeros(0))
    if not dates:
        raise RecordError("no usable nights")
    return Nights(dates, np.array(inflow), np.array(drop).reshape(len(dates), len(keep)),
                  [records.sensors[s] for s in keep], warnings)


def timeline(first: datetime, days: int, step_minutes: int = 15) -> list[datetime]:
    return [first + timedelta(minutes=step_minutes * k) for k in range(days * 1440 // step_minutes)]
