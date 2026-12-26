"""Steady-state network solver (Todini-Pilati global gradient method, as used by EPANET).

Many scenarios are solved at once: every input may carry a leading batch dimension.
Head loss follows Hazen-Williams. A leak can be a fixed outflow (just add it to the demand)
or an emitter whose flow follows the pressure, ``q = c * sqrt(p)``.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .network import Network

EXPONENT = 1.852


class ConvergenceError(RuntimeError):
    """The solver did not reach a balanced solution."""


class Solver:
    def __init__(self, network: Network) -> None:
        self.network = network
        self.node_ids = [j.id for j in network.junctions]
        self.node_index = {n: i for i, n in enumerate(self.node_ids)}
        self.elevation = np.array([j.elevation for j in network.junctions])
        self.base_demand = np.array([j.demand_lps for j in network.junctions])
        self.roughness = np.array([p.roughness for p in network.pipes])
        n_pipes, n_nodes = len(network.pipes), len(self.node_ids)
        self._b = np.zeros((n_pipes, n_nodes))  # +1 at the pipe's start, -1 at its end
        self._b_inlet = np.zeros(n_pipes)
        for k, p in enumerate(network.pipes):
            for node, sign in ((p.start, 1.0), (p.end, -1.0)):
                if node == network.inlet.id:
                    self._b_inlet[k] = sign
                else:
                    self._b[k, self.node_index[node]] = sign
        length = np.array([p.length for p in network.pipes])
        diameter = np.array([p.diameter_mm for p in network.pipes]) / 1000
        self._geometry = 10.667 * length / diameter**4.871
        self._area = np.pi * diameter**2 / 4
        # Maps pipe conductances to the flattened node matrix; each pipe touches 4 entries.
        neighbours: list[set[int]] = [set() for _ in range(n_nodes)]
        rows, cols, values = [], [], []
        for k in range(n_pipes):
            ends = np.flatnonzero(self._b[k])
            if len(ends) == 2:
                neighbours[ends[0]].add(int(ends[1]))
                neighbours[ends[1]].add(int(ends[0]))
            for i in ends:
                for j in ends:
                    rows.append(i * n_nodes + j)
                    cols.append(k)
                    values.append(self._b[k, i] * self._b[k, j])
        self._assemble = sparse.csr_matrix((values, (rows, cols)), shape=(n_nodes**2, n_pipes))
        # Nodes that do not touch each other can be eliminated by hand before the dense solve.
        # In a network split at every pipe that is more than half of them.
        easy: set[int] = set()
        for i in sorted(range(n_nodes), key=lambda i: len(neighbours[i])):
            if not neighbours[i] & easy:
                easy.add(i)
        self._easy = np.array(sorted(easy))
        self._hard = np.array(sorted(set(range(n_nodes)) - easy), dtype=int)

    def solve(
        self,
        demand_lps: np.ndarray,
        inlet_head: float | np.ndarray | None = None,
        emitter: np.ndarray | None = None,
        roughness: np.ndarray | None = None,
        start: tuple[np.ndarray, np.ndarray] | None = None,
        max_iter: int = 60,
        tol: float = 1e-5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(head in m, pipe flow in L/s)`` with shapes ``(batch, nodes)``, ``(batch, pipes)``.

        ``emitter`` is the coefficient c per junction in L/s per sqrt(m).
        ``start`` is an earlier result for a similar case; it only saves iterations.
        ``tol`` is the largest change allowed in the last step, in L/s and in m.
        """
        demand = np.atleast_2d(np.asarray(demand_lps, float)) / 1000
        c = np.zeros((1, 1)) if emitter is None else np.atleast_2d(np.asarray(emitter, float)) / 1000
        rough = np.atleast_2d(self.roughness if roughness is None else np.asarray(roughness, float))
        h0 = np.atleast_1d(np.asarray(
            self.network.inlet.head if inlet_head is None else inlet_head, float))
        batch = max(demand.shape[0], c.shape[0], rough.shape[0], h0.shape[0])
        demand = np.broadcast_to(demand, (batch, len(self.node_ids)))
        c = np.broadcast_to(c, demand.shape)
        h0 = np.broadcast_to(h0, (batch,))
        r = np.broadcast_to(self._geometry / rough**EXPONENT, (batch, len(self._geometry)))

        b = self._b
        fixed = h0[:, None] * self._b_inlet
        flow = np.broadcast_to(0.3 * self._area, r.shape).copy()  # start at 0.3 m/s everywhere
        head = np.repeat(h0[:, None], b.shape[1], axis=1)
        if start is not None:
            head = np.broadcast_to(start[0], head.shape).copy()
            flow = np.broadcast_to(start[1] / 1000, flow.shape).copy()
        diag = np.arange(b.shape[1])
        for _ in range(max_iter):
            magnitude = np.abs(flow)
            loss = r * flow * magnitude ** (EXPONENT - 1)
            # The floor keeps idle pipes from making the matrix singular. It changes the step,
            # not the solution, because the loss itself stays exact.
            slope = np.maximum(EXPONENT * r * magnitude ** (EXPONENT - 1), 1e-2)
            pressure = np.maximum(head - self.elevation, 1e-3)
            leak = c * np.sqrt(pressure)
            leak_slope = leak / (2 * pressure)
            explicit = flow + (fixed - loss) / slope
            matrix = (self._assemble @ (1 / slope).T).T.reshape(batch, len(diag), len(diag)).copy()
            matrix[:, diag, diag] += leak_slope
            rhs = -demand - leak + leak_slope * head - explicit @ b
            new_head = self._linear_solve(matrix, rhs)
            new_flow = explicit + (new_head @ b.T) / slope
            change = np.abs(new_flow - flow).max()
            head_change = np.abs(new_head - head).max()
            head, flow = new_head, new_flow
            if change * 1000 < tol and head_change < tol:
                return head, flow * 1000
        raise ConvergenceError(f"no balance after {max_iter} iterations; check demands and pipe sizes")

    def _linear_solve(self, matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        easy, hard = self._easy, self._hard
        pivot = matrix[:, easy, easy]
        out = np.empty_like(rhs)
        if len(hard):
            coupling = matrix[:, hard[:, None], easy]
            scaled = coupling / pivot[:, None, :]
            reduced = matrix[:, hard[:, None], hard] - scaled @ coupling.transpose(0, 2, 1)
            target = rhs[:, hard] - (scaled @ rhs[:, easy, None])[..., 0]
            out[:, hard] = np.linalg.solve(reduced, target[..., None])[..., 0]
            out[:, easy] = (rhs[:, easy] - (out[:, None, hard] @ coupling)[:, 0]) / pivot
        else:
            out[:, easy] = rhs[:, easy] / pivot
        return out

    def leak_flow(self, head: np.ndarray, emitter: np.ndarray) -> np.ndarray:
        """Emitter outflow in L/s for the solved heads."""
        return np.asarray(emitter) * np.sqrt(np.maximum(head - self.elevation, 1e-3))
