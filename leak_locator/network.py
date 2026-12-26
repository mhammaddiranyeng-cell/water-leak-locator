"""Pipe network of one district metered area (DMA): a single inlet, junctions and pipes."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


class NetworkError(ValueError):
    """The network description is incomplete or uses something this tool cannot model."""


@dataclass(frozen=True)
class Junction:
    id: str
    x: float
    y: float
    elevation: float  # m
    demand_lps: float  # average demand, L/s


@dataclass(frozen=True)
class Inlet:
    id: str
    x: float
    y: float
    head: float  # m


@dataclass(frozen=True)
class Pipe:
    id: str
    start: str
    end: str
    length: float  # m
    diameter_mm: float
    roughness: float = 130.0  # Hazen-Williams C


@dataclass(frozen=True)
class Network:
    name: str
    inlet: Inlet
    junctions: tuple[Junction, ...]
    pipes: tuple[Pipe, ...]

    def __post_init__(self) -> None:
        ids = [self.inlet.id, *(j.id for j in self.junctions)]
        if len(set(ids)) != len(ids):
            raise NetworkError("node ids must be unique")
        if len({p.id for p in self.pipes}) != len(self.pipes):
            raise NetworkError("pipe ids must be unique")
        if not self.junctions or not self.pipes:
            raise NetworkError("the network needs at least one junction and one pipe")
        known = set(ids)
        neighbours: dict[str, set[str]] = {i: set() for i in ids}
        for p in self.pipes:
            for node in (p.start, p.end):
                if node not in known:
                    raise NetworkError(f"pipe {p.id} refers to unknown node {node}")
            if p.start == p.end:
                raise NetworkError(f"pipe {p.id} starts and ends at {p.start}")
            if not (p.length > 0 and p.diameter_mm > 0 and p.roughness > 0):
                raise NetworkError(f"pipe {p.id} needs positive length, diameter and roughness")
            neighbours[p.start].add(p.end)
            neighbours[p.end].add(p.start)
        seen, stack = {self.inlet.id}, [self.inlet.id]
        while stack:
            for nxt in neighbours[stack.pop()] - seen:
                seen.add(nxt)
                stack.append(nxt)
        if seen != known:
            raise NetworkError(f"not connected to the inlet: {', '.join(sorted(known - seen))}")

    @property
    def total_length(self) -> float:
        return sum(p.length for p in self.pipes)

    def position(self, node: str) -> tuple[float, float]:
        for n in (self.inlet, *self.junctions):
            if n.id == node:
                return n.x, n.y
        raise KeyError(node)

    def split(self, points: dict[str, float]) -> Network:
        """Insert a zero-demand junction in each named pipe, at a fraction of its length.

        The junction inserted in pipe ``P7`` is called ``@P7``. Splitting a pipe does not
        change the hydraulics; it only gives a leak somewhere to sit.
        """
        elevation = {self.inlet.id: None, **{j.id: j.elevation for j in self.junctions}}
        junctions, pipes = list(self.junctions), []
        for p in self.pipes:
            if p.id not in points:
                pipes.append(p)
                continue
            f = points[p.id]
            if not 0 < f < 1:
                raise ValueError("split fraction must be between 0 and 1")
            (xa, ya), (xb, yb) = self.position(p.start), self.position(p.end)
            za, zb = elevation[p.start], elevation[p.end]
            za = zb if za is None else za
            zb = za if zb is None else zb
            mid = f"@{p.id}"
            junctions.append(
                Junction(mid, xa + f * (xb - xa), ya + f * (yb - ya), za + f * (zb - za), 0.0)
            )
            pipes.append(replace(p, id=f"{p.id}:a", end=mid, length=p.length * f))
            pipes.append(replace(p, id=f"{p.id}:b", start=mid, length=p.length * (1 - f)))
        return Network(self.name, self.inlet, tuple(junctions), tuple(pipes))

    def node_distances(self) -> tuple[list[str], np.ndarray]:
        """Shortest distance along the pipes between every pair of nodes."""
        ids = [self.inlet.id, *(j.id for j in self.junctions)]
        index = {n: i for i, n in enumerate(ids)}
        d = np.full((len(ids), len(ids)), np.inf)
        np.fill_diagonal(d, 0.0)
        for p in self.pipes:
            a, b = index[p.start], index[p.end]
            d[a, b] = d[b, a] = min(d[a, b], p.length)
        for k in range(len(ids)):
            d = np.minimum(d, d[:, k : k + 1] + d[k : k + 1, :])
        return ids, d

    # ---- files -------------------------------------------------------------------------

    def to_json(self) -> str:
        i = self.inlet
        data = {
            "name": self.name,
            "inlet": {"id": i.id, "x": i.x, "y": i.y, "head": i.head},
            "junctions": [vars(j) for j in self.junctions],
            "pipes": [vars(p) for p in self.pipes],
        }
        return json.dumps(data, indent=1)


def load_network(path: str | Path) -> Network:
    """Read a network from JSON or from an EPANET ``.inp`` file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".inp":
        return parse_inp(text, path.stem)
    try:
        data = json.loads(text)
        return Network(
            data.get("name", path.stem),
            Inlet(**data["inlet"]),
            tuple(Junction(**j) for j in data["junctions"]),
            tuple(Pipe(**p) for p in data["pipes"]),
        )
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise NetworkError(f"{path.name}: not a valid network file ({exc})") from exc


_FLOW_TO_LPS = {"LPS": 1.0, "LPM": 1 / 60, "MLD": 1e6 / 86400, "CMH": 1 / 3.6, "CMD": 1 / 86.4}


def parse_inp(text: str, name: str = "network") -> Network:
    """Parse the subset of EPANET's format that a gravity- or PRV-fed DMA needs.

    Anything that would change the hydraulics and is not modelled (pumps, valves, tanks,
    closed pipes, US units, other head-loss formulas) is refused rather than ignored.
    """
    sections: dict[str, list[list[str]]] = {}
    current = ""
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            current = line.strip("[]").upper()
        else:
            sections.setdefault(current, []).append(line.split())

    for unsupported in ("PUMPS", "VALVES", "TANKS", "EMITTERS"):
        if sections.get(unsupported):
            raise NetworkError(f"[{unsupported}] is not supported; export the DMA on its own")
    options = {row[0].upper(): row[1].upper() for row in sections.get("OPTIONS", []) if len(row) > 1}
    units = options.get("UNITS", "GPM")
    if units not in _FLOW_TO_LPS:
        raise NetworkError(f"flow units {units} are not supported; use metric units such as LPS")
    if options.get("HEADLOSS", "H-W") != "H-W":
        raise NetworkError("only the Hazen-Williams (H-W) head-loss formula is supported")
    multiplier = next(
        (float(r[2]) for r in sections.get("OPTIONS", [])
         if [w.upper() for w in r[:2]] == ["DEMAND", "MULTIPLIER"]), 1.0)
    to_lps = _FLOW_TO_LPS[units] * multiplier

    reservoirs = sections.get("RESERVOIRS", [])
    if len(reservoirs) != 1:
        raise NetworkError(f"expected exactly one reservoir (the DMA inlet), found {len(reservoirs)}")
    try:
        xy = {r[0]: (float(r[1]), float(r[2])) for r in sections.get("COORDINATES", [])}
        # A [DEMANDS] entry replaces the junction's own demand; several entries add up.
        extra: dict[str, float] = {}
        for r in sections.get("DEMANDS", []):
            extra[r[0]] = extra.get(r[0], 0.0) + float(r[1])
        rid, head = reservoirs[0][0], float(reservoirs[0][1])
        inlet = Inlet(rid, *xy.get(rid, (0.0, 0.0)), head)
        junctions = tuple(
            Junction(
                r[0], *xy.get(r[0], (0.0, 0.0)), float(r[1]),
                extra.get(r[0], float(r[2]) if len(r) > 2 else 0.0) * to_lps,
            )
            for r in sections.get("JUNCTIONS", [])
        )
        pipes = []
        closed = {r[0] for r in sections.get("STATUS", []) if r[1].upper() == "CLOSED"}
        for r in sections.get("PIPES", []):
            if r[0] in closed or (len(r) > 7 and r[7].upper() == "CLOSED"):
                raise NetworkError(f"pipe {r[0]} is closed; remove it from the file")
            pipes.append(Pipe(r[0], r[1], r[2], float(r[3]), float(r[4]), float(r[5])))
    except (IndexError, ValueError) as exc:
        if isinstance(exc, NetworkError):
            raise
        raise NetworkError(f"could not read the .inp file: {exc}") from exc
    return Network(name, inlet, junctions, tuple(pipes))


def demo_network() -> Network:
    """A made-up hillside district: 36 junctions in a partly looped grid, about 8 km of pipe."""
    n, spacing = 6, 150.0
    rng = np.random.default_rng(4)
    junctions = []
    for row in range(n):
        for col in range(n):
            junctions.append(Junction(
                f"J{row * n + col + 1}",
                col * spacing, row * spacing,
                round(12 + 3.0 * row + 1.0 * col + float(rng.uniform(-1, 1)), 1),
                round(float(rng.uniform(0.15, 0.55)), 2),
            ))
    # Streets without a pipe: leaves a few dead ends, as in real districts.
    missing = {(3, 9), (8, 14), (11, 12), (16, 17), (20, 26), (23, 29), (25, 31), (34, 35), (13, 14)}
    pipes = []

    def add(a: int, b: int) -> None:
        if (a, b) in missing:
            return
        main = (a - 1) // n == 2 and (b - 1) // n == 2 or (a - 1) % n == (b - 1) % n == 2
        diameter = 150.0 if main else float(rng.choice([80, 100, 100]))
        pipes.append(Pipe(
            f"P{len(pipes) + 1}", f"J{a}", f"J{b}",
            round(spacing * float(rng.uniform(0.95, 1.15)), 0), diameter,
            float(rng.choice([110, 120, 130])),
        ))

    for row in range(n):
        for col in range(n):
            k = row * n + col + 1
            if col < n - 1:
                add(k, k + 1)
            if row < n - 1:
                add(k, k + n)
    pipes.insert(0, Pipe("P0", "INLET", "J13", 200.0, 200.0, 130.0))
    return Network("demo-district", Inlet("INLET", -180.0, 300.0, 75.0), tuple(junctions), tuple(pipes))
