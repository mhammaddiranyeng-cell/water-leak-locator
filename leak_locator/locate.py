"""Where is the leak? Bayesian comparison of every pipe against the measured pressure change.

For each pipe the hydraulic model predicts how much every logger should drop if the leak
were there. The measured drop is compared with each prediction, taking into account

* the scatter seen between nights in the logger data itself, and
* how much the prediction moves when pipe roughness and leak size are not known exactly, and with the position of the leak along the pipe.

One extra hypothesis, "consumption went up everywhere", competes with the pipes, so that
a holiday or a new building is not reported as a leak.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2

from .hydraulics import Solver
from .network import Network
from .nightflow import NightFlowResult
from .records import Nights


@dataclass(frozen=True)
class LocateConfig:
    roughness_cv: float = 0.10  # uncertainty of each pipe's Hazen-Williams C
    logger_sd: float = 0.02  # m, smallest believable night-average error of one logger
    samples: int = 24  # roughness samples behind the model-error estimate
    demand_prior: float = 0.10  # prior probability of "consumption went up everywhere"
    zone: float = 0.90  # probability the search zone should contain
    seed: int = 0


@dataclass
class PipeScore:
    pipe: str
    probability: float
    length: float
    x: float
    y: float


@dataclass
class LocateResult:
    pipes: list[PipeScore]  # most likely first; probabilities are conditional on a single leak
    zone: list[str]  # smallest set of pipes holding ``zone`` of the probability
    zone_level: float
    zone_length: float
    total_length: float
    demand_probability: float  # posterior of "consumption went up everywhere"
    fit_p_value: float  # small when nothing considered explains the pressures
    observed: dict[str, float]  # logger -> measured pressure change, m
    predicted: dict[str, float]  # the same for the best pipe
    warnings: list[str] = field(default_factory=list)

    @property
    def best(self) -> PipeScore:
        return self.pipes[0]


class SignatureModel:
    """Pressure drop at every junction for a leak in the middle of every pipe."""

    def __init__(self, network: Network, config: LocateConfig = LocateConfig()) -> None:
        self.network, self.config = network, config
        self.refined = network.split({p.id: 0.5 for p in network.pipes})
        self.solver = Solver(self.refined)
        self.n_junctions = len(network.junctions)
        self.pipe_ids = [p.id for p in network.pipes]
        self.lengths = np.array([p.length for p in network.pipes])

    def signatures(self, night_demand_lps: float, leak_lps: float, leak_se: float = 0.0
                   ) -> np.ndarray:
        """Shape ``(samples, pipes + 1, junctions)``; sample 0 uses the nominal model.

        The last row of each sample is the "consumption went up everywhere" case.
        """
        cfg, solver = self.config, self.solver
        rng = np.random.default_rng(cfg.seed)
        n_pipes, n_nodes = len(self.pipe_ids), len(solver.node_ids)
        base = solver.base_demand
        if base.sum() <= 0:
            raise ValueError("the network has no demand; the night demand cannot be shared out")
        share = base / base.sum()
        z = rng.standard_normal((cfg.samples, n_pipes))
        z[0] = 0
        # Both halves of a split pipe are the same physical pipe.
        rough = np.repeat(np.exp(cfg.roughness_cv * z), 2, axis=1) * solver.roughness
        sizes = leak_lps + leak_se * rng.standard_normal(cfg.samples)
        sizes[0] = leak_lps
        sizes = np.maximum(sizes, 0.2 * leak_lps)

        extra = np.zeros((n_pipes + 2, n_nodes))  # row 0: no leak
        extra[np.arange(n_pipes) + 1, self.n_junctions + np.arange(n_pipes)] = 1.0
        extra[-1] = share
        out = np.empty((cfg.samples, n_pipes + 1, self.n_junctions))
        last = None
        for s in range(cfg.samples):
            last = solver.solve(
                night_demand_lps * share + sizes[s] * extra, roughness=rough[s], start=last,
                tol=1e-3)
            head = last[0]
            out[s] = (head[1:] - head[0])[:, : self.n_junctions]
        return out

    def position_spread(self, night_demand_lps: float, leak_lps: float) -> np.ndarray:
        """Standard deviation of the signature when the leak may be anywhere along the pipe.

        Shape ``(pipes + 1, junctions)``, signed: along one pipe all loggers move together.
        Taken from leaks at the two ends, assuming a uniform position in between.
        """
        solver, n = self.solver, self.n_junctions
        share = solver.base_demand / solver.base_demand.sum()
        extra = np.zeros((n + 1, len(solver.node_ids)))
        extra[np.arange(n) + 1, np.arange(n)] = leak_lps
        head, _ = solver.solve(night_demand_lps * share + extra, tol=1e-3)
        # A leak at the inlet itself (index n) changes nothing in the district.
        at_node = np.vstack([(head[1:] - head[0])[:, :n], np.zeros(n)])
        index = {j.id: i for i, j in enumerate(self.network.junctions)}
        spread = [at_node[index.get(p.end, n)] - at_node[index.get(p.start, n)]
                  for p in self.network.pipes]
        return np.vstack([*spread, np.zeros(n)]) / np.sqrt(12)


def _zone(probability: np.ndarray, level: float) -> np.ndarray:
    order = np.argsort(-probability, kind="stable")
    count = int(np.searchsorted(np.cumsum(probability[order]), level - 1e-12)) + 1
    return order[:count]


def night_covariance(drop: np.ndarray, onset: int, floor_sd: float) -> np.ndarray:
    """Night-to-night covariance of the loggers, estimated separately before and after onset.

    With few nights the raw estimate is unreliable, so it is shrunk towards its diagonal.
    """
    before, after = drop[:onset], drop[onset:]
    residual = np.vstack([before - before.mean(axis=0), after - after.mean(axis=0)])
    dof = max(len(residual) - 2, 1)
    cov = residual.T @ residual / dof
    weight = min(1.0, drop.shape[1] / dof)
    cov = (1 - weight) * cov + weight * np.diag(np.diag(cov))
    return cov + floor_sd**2 * np.eye(len(cov))


def posterior(
    observed: np.ndarray, signatures: np.ndarray, spread: np.ndarray, noise: np.ndarray,
    prior: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior probability and squared Mahalanobis distance of every hypothesis.

    ``signatures`` has shape ``(samples, hypotheses, loggers)``, ``spread`` the same without
    the samples.
    """
    log_p, distance = np.empty(len(prior)), np.empty(len(prior))
    for i in range(len(prior)):
        cloud = signatures[:, i]
        cov = noise + np.cov(cloud, rowvar=False).reshape(noise.shape)
        cov = cov + np.outer(spread[i], spread[i])
        chol = np.linalg.cholesky(cov)
        white = np.linalg.solve(chol, observed - cloud[0])
        distance[i] = white @ white
        log_p[i] = np.log(prior[i]) - np.log(np.diag(chol)).sum() - distance[i] / 2
    p = np.exp(log_p - log_p.max())
    return p / p.sum(), distance


def locate(
    network: Network,
    nights: Nights,
    flow: NightFlowResult,
    config: LocateConfig = LocateConfig(),
    model: SignatureModel | None = None,  # pass one to reuse it for several calls
) -> LocateResult:
    """Rank the pipes. Needs a detected change and at least two nights after its onset."""
    if not flow.detected or flow.onset_night is None:
        raise ValueError("no leak was detected, so there is nothing to locate")
    if not nights.sensors:
        raise ValueError("no usable pressure loggers")
    onset = flow.onset_night
    n_after = len(nights.dates) - onset
    if n_after < 2:
        raise ValueError("wait for at least two nights after the leak started")
    model = model or SignatureModel(network, config)
    index = {j.id: i for i, j in enumerate(network.junctions)}
    unknown = [s for s in nights.sensors if s not in index]
    if unknown:
        raise ValueError(f"loggers not in the network: {', '.join(unknown)}")
    cols = [index[s] for s in nights.sensors]

    observed = nights.drop[onset:].mean(axis=0) - nights.drop[:onset].mean(axis=0)
    noise = night_covariance(nights.drop, onset, config.logger_sd) * (1 / onset + 1 / n_after)
    signatures = model.signatures(flow.baseline_lps, flow.leak_lps, flow.leak_se_lps)[:, :, cols]
    spread = model.position_spread(flow.baseline_lps, flow.leak_lps)[:, cols]
    prior = np.append(
        (1 - config.demand_prior) * model.lengths / model.lengths.sum(), config.demand_prior)
    p, distance = posterior(observed, signatures, spread, noise, prior)

    demand_probability = float(p[-1])
    pipe_p = p[:-1] / max(p[:-1].sum(), 1e-300)
    order = np.argsort(-pipe_p, kind="stable")
    zone = _zone(pipe_p, config.zone)
    fit = float(chi2.sf(distance.min(), df=len(cols)))
    warnings = []
    if fit < 0.01:
        warnings.append(
            "The pressures do not fit a leak on any pipe. Check for a logger that was moved or "
            "has drifted, a valve that was opened or closed, or a wrong pipe size in the model.")
    if demand_probability > config.demand_prior:
        warnings.append(
            "A general rise in consumption also fits these pressures. Before digging, rule out "
            "holidays, new customers and tanks being filled at night.")
    if len(cols) < 3:
        warnings.append("Fewer than three loggers: expect a large search zone.")

    where = {n: network.position(n) for n in {q for p_ in network.pipes for q in (p_.start, p_.end)}}
    scores = []
    for i in order:
        pipe = network.pipes[i]
        (xa, ya), (xb, yb) = where[pipe.start], where[pipe.end]
        scores.append(PipeScore(pipe.id, float(pipe_p[i]), pipe.length, (xa + xb) / 2, (ya + yb) / 2))
    return LocateResult(
        pipes=scores,
        zone=[model.pipe_ids[i] for i in zone],
        zone_level=config.zone,
        zone_length=float(model.lengths[zone].sum()),
        total_length=network.total_length,
        demand_probability=demand_probability,
        fit_p_value=fit,
        observed=dict(zip(nights.sensors, map(float, observed))),
        predicted=dict(zip(nights.sensors, map(float, signatures[0, order[0]]))),
        warnings=warnings,
    )
