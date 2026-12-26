"""Where should the loggers go? Greedy choice that makes leaks easiest to tell apart."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .locate import LocateConfig, SignatureModel
from .network import Network


@dataclass(frozen=True)
class PlacementStep:
    sensor: str
    expected_error_m: float  # model estimate after adding this logger; use it to compare layouts


def confusion_distance(network: Network) -> np.ndarray:
    """Distance along the pipes between the midpoints of every two pipes."""
    refined = network.split({p.id: 0.5 for p in network.pipes})
    ids, dist = refined.node_distances()
    where = {n: i for i, n in enumerate(ids)}
    mids = [where[f"@{p.id}"] for p in network.pipes]
    return dist[np.ix_(mids, mids)]


def place(
    network: Network,
    count: int,
    leak_lps: float = 2.0,
    night_factor: float = 0.2,
    noise_sd: float = 0.02,
    fixed: tuple[str, ...] = (),
    config: LocateConfig = LocateConfig(),
) -> list[PlacementStep]:
    """Pick ``count`` junctions one after the other.

    Two leaks are easy to confuse when their pressure signatures are close compared with the
    noise. The score is the distance between such pairs, averaged over all pairs and weighted
    by how likely they are to be mixed up (Bhattacharyya overlap). ``noise_sd`` is the error of one gauge, in m, after
    averaging over the nights before and after the leak.
    """
    ids = [j.id for j in network.junctions]
    if not 1 <= count <= len(ids):
        raise ValueError(f"the number of loggers must be between 1 and {len(ids)}")
    if set(fixed) - set(ids) or len(fixed) > count:
        raise ValueError("fixed loggers must exist in the network and fit within the count")
    model = SignatureModel(network, config)
    night = night_factor * float(model.solver.base_demand.sum())
    cloud = model.signatures(night, leak_lps)[:, :-1]
    signature = cloud[0]
    # Error covariance between junctions: logger noise, the inlet gauge that every reading is
    # taken against, and the part of the model error the loggers share. Two loggers next to
    # each other share almost all of it, which is why the second one adds little.
    centred = (cloud - cloud.mean(axis=0)).reshape(-1, cloud.shape[2])
    covariance = centred.T @ centred / (len(cloud) - 1) / cloud.shape[1]
    covariance += noise_sd**2 * (np.eye(len(ids)) + 1)
    gap = signature[:, None, :] - signature[None, :, :]
    weight = np.outer(model.lengths, model.lengths) / model.lengths.sum() ** 2
    distance = confusion_distance(network)

    def score(sensors: list[int]) -> float:
        d = gap[:, :, sensors]
        inverse = np.linalg.inv(covariance[np.ix_(sensors, sensors)])
        separation = ((d @ inverse) * d).sum(axis=2)
        confusion = weight * np.exp(-separation / 8)
        per_leak = (confusion * distance).sum(axis=1) / confusion.sum(axis=1)
        return float(per_leak @ model.lengths / model.lengths.sum())

    chosen: list[int] = []
    steps: list[PlacementStep] = []
    while len(chosen) < count:
        if len(chosen) < len(fixed):
            best = ids.index(fixed[len(chosen)])
        else:
            options = [i for i in range(len(ids)) if i not in chosen]
            best = min(options, key=lambda i: score([*chosen, i]))
        chosen.append(best)
        steps.append(PlacementStep(ids[best], score(chosen)))
    return steps
