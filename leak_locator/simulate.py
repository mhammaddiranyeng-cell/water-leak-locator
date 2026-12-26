"""Synthetic logger data from a 'true' district that differs from the model on paper."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .hydraulics import Solver
from .network import Network
from .records import Records, timeline

# Average use per hour of the day, relative to the daily mean.
DIURNAL = np.array([
    0.35, 0.25, 0.20, 0.20, 0.25, 0.50, 1.20, 1.80, 1.70, 1.40, 1.20, 1.15,
    1.25, 1.30, 1.15, 1.05, 1.10, 1.30, 1.60, 1.70, 1.45, 1.10, 0.80, 0.50,
])


@dataclass(frozen=True)
class Leak:
    pipe: str
    fraction: float  # position along the pipe, 0 to 1
    size_lps: float  # outflow at 40 m pressure
    start_day: int


@dataclass(frozen=True)
class Truth:
    """What the simulated district does that the operator does not know."""

    roughness_cv: float = 0.10  # real pipe roughness against the drawings
    demand_cv: float = 0.25  # real average use per junction against the billing data
    night_cv: float = 0.30  # one junction, one night (a roof tank filling, a guest)
    sample_cv: float = 0.50  # one junction, one 15-minute sample
    logger_noise: float = 0.10  # m, per sample
    logger_offset: float = 0.5  # m, constant calibration error per logger
    inlet_sd: float = 0.5  # m, supply pressure from day to day


def simulate(
    network: Network,
    sensors: list[str],
    days: int = 28,
    leaks: tuple[Leak, ...] = (),
    demand_step: tuple[int, float] | None = None,
    seed: int = 0,
    truth: Truth = Truth(),
    hours: tuple[float, float] = (0, 24),
    first: datetime = datetime(2026, 11, 1),
) -> Records:
    """Simulate 15-minute logger data.

    ``demand_step=(day, extra_lps)`` spreads extra consumption over all junctions from that
    day on. ``hours`` limits the simulation to part of each day, which is all the analysis
    needs and is much faster.
    """
    rng = np.random.default_rng(seed)
    rough = np.exp(truth.roughness_cv * rng.standard_normal(len(network.pipes)))
    by_pipe = {leak.pipe: leak for leak in leaks}
    if len(by_pipe) != len(leaks):
        raise ValueError("only one leak per pipe")
    missing = set(by_pipe) - {p.id for p in network.pipes}
    if missing:
        raise ValueError(f"unknown pipe: {', '.join(sorted(missing))}")
    real = network.split({leak.pipe: leak.fraction for leak in leaks})
    solver = Solver(real)
    factor = dict(zip((p.id for p in network.pipes), rough))
    rough_real = solver.roughness * np.array([factor[p.id.split(":")[0]] for p in real.pipes])

    times = [t for t in timeline(first, days) if hours[0] <= t.hour + t.minute / 60 < hours[1]]
    day = np.array([(t - first).days for t in times])
    hour = np.array([t.hour for t in times])
    n_real, n = len(solver.node_ids), len(network.junctions)

    def lognormal(cv: float, shape: tuple[int, ...]) -> np.ndarray:
        s = np.sqrt(np.log1p(cv**2))
        return np.exp(s * rng.standard_normal(shape) - s**2 / 2)

    base = np.array([j.demand_lps for j in network.junctions]) * lognormal(truth.demand_cv, (n,))
    use = (base * DIURNAL[hour][:, None]
           * lognormal(truth.night_cv, (days, n))[day]
           * lognormal(truth.sample_cv, (len(times), n)))
    if demand_step is not None:
        use += np.where(day >= demand_step[0], demand_step[1], 0.0)[:, None] * base / base.sum()
    demand = np.zeros((len(times), n_real))
    demand[:, :n] = use
    emitter = np.zeros((len(times), n_real))
    for leak in leaks:
        emitter[:, solver.node_index[f"@{leak.pipe}"]] = (
            np.where(day >= leak.start_day, leak.size_lps / np.sqrt(40.0), 0.0))
    inlet = network.inlet.head + truth.inlet_sd * rng.standard_normal(days)[day]

    head = np.empty((len(times), n_real))
    for a in range(0, len(times), 512):
        part = slice(a, a + 512)
        head[part], _ = solver.solve(demand[part], inlet[part], emitter[part], rough_real)
    inflow = demand.sum(axis=1) + solver.leak_flow(head, emitter).sum(axis=1)

    cols = [solver.node_index[s] for s in sensors]
    offset = truth.logger_offset * rng.standard_normal(len(sensors) + 1)
    noise = truth.logger_noise * rng.standard_normal((len(times), len(sensors) + 1))
    # The inlet gauge sits at street level; its elevation cancels in the analysis.
    gauge = np.column_stack([inlet - 15.0, head[:, cols] - solver.elevation[cols]]) + offset + noise
    inflow = inflow * (1 + 0.01 * rng.standard_normal(len(times)))
    return Records(times, np.round(inflow, 3), np.round(gauge[:, 0], 2), list(sensors),
                   np.round(gauge[:, 1:], 2))
