"""End-to-end trials: random leaks in simulated districts, scored against the truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .locate import LocateConfig, SignatureModel, locate
from .network import Network
from .nightflow import detect
from .records import nightly
from .simulate import Leak, Truth, simulate

BASELINE_NIGHTS = 14
LEAK_DAY = 18
DAYS = 25


@dataclass(frozen=True)
class Trial:
    detected: bool
    delay_nights: float  # nights with the leak needed to raise the alarm
    error_m: float  # along the pipes, from the best pipe's midpoint to the leak
    simple_error_m: float  # the same for "go to the logger that dropped most"
    in_zone: bool
    zone_share: float  # share of the pipe length inside the search zone


@dataclass(frozen=True)
class Summary:
    trials: int
    detected: float
    delay_nights: float
    error_m: float
    simple_error_m: float
    in_zone: float
    zone_share: float


def leak_distance(network: Network, leak: Leak) -> dict[str, float]:
    """Distance along the pipes from a leak to every pipe midpoint and junction."""
    points = {p.id: 0.5 for p in network.pipes}
    points.pop(leak.pipe)
    pipe = next(p for p in network.pipes if p.id == leak.pipe)
    ids, dist = network.split({**points, leak.pipe: leak.fraction}).node_distances()
    row = dict(zip(ids, map(float, dist[ids.index(f"@{leak.pipe}")])))
    row[f"@{leak.pipe}"] = abs(leak.fraction - 0.5) * pipe.length
    return row


def run_trial(network: Network, sensors: list[str], size_lps: float, seed: int,
              model: SignatureModel, truth: Truth = Truth()) -> Trial:
    rng = np.random.default_rng([seed, 99])
    lengths = np.array([p.length for p in network.pipes])
    pipe = network.pipes[int(rng.choice(len(lengths), p=lengths / lengths.sum()))]
    leak = Leak(pipe.id, float(rng.uniform(0.05, 0.95)), size_lps, LEAK_DAY)
    records = simulate(network, sensors, DAYS, (leak,), seed=seed, truth=truth, hours=(2, 4))
    nights = nightly(records)
    flow = detect(nights.inflow_lps, BASELINE_NIGHTS)
    if not flow.detected or len(nights.dates) - flow.onset_night < 2:
        return Trial(False, np.nan, np.nan, np.nan, False, np.nan)
    result = locate(network, nights, flow, model.config, model)
    away = leak_distance(network, leak)
    lowest = min(result.observed, key=result.observed.get)
    return Trial(
        True, flow.alarm_night - LEAK_DAY + 1,
        away[f"@{result.best.pipe}"], away[lowest], leak.pipe in result.zone,
        result.zone_length / result.total_length)


def summarise(trials: list[Trial]) -> Summary:
    found = [t for t in trials if t.detected]
    if not found:
        return Summary(len(trials), 0.0, *[float("nan")] * 5)
    return Summary(
        len(trials), len(found) / len(trials),
        float(np.median([t.delay_nights for t in found])),
        float(np.median([t.error_m for t in found])),
        float(np.median([t.simple_error_m for t in found])),
        float(np.mean([t.in_zone for t in found])),
        float(np.median([t.zone_share for t in found])),
    )


def run(network: Network, layouts: dict[str, list[str]], sizes: list[float], trials: int,
        config: LocateConfig = LocateConfig(), truth: Truth = Truth()
        ) -> list[tuple[str, float, Summary]]:
    model = SignatureModel(network, config)
    return [
        (name, size, summarise(
            [run_trial(network, sensors, size, seed, model, truth) for seed in range(trials)]))
        for name, sensors in layouts.items() for size in sizes
    ]


def false_alarm_rate(network: Network, trials: int, days: int = 44) -> float:
    """Share of leak-free districts that raise an alarm in the nights after the baseline."""
    alarms = 0
    for seed in range(trials):
        records = simulate(network, [network.junctions[0].id], days, seed=10_000 + seed, hours=(2, 4))
        alarms += detect(nightly(records).inflow_lps, BASELINE_NIGHTS).detected
    return alarms / trials
