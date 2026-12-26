"""How often do the warnings appear when they should, and when they should not?

Run from the repository root: python examples/check_warnings.py [one|two|demand|quiet]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leak_locator.benchmark import false_alarm_rate
from leak_locator.locate import SignatureModel, locate
from leak_locator.network import demo_network
from leak_locator.nightflow import detect
from leak_locator.records import nightly
from leak_locator.simulate import Leak, simulate

SENSORS = ["J35", "J31", "J6", "J2", "J25", "J3"]
RUNS = 24


def case(kind: str, seed: int, pipes: int) -> dict:
    rng = np.random.default_rng(seed)
    if kind == "two":
        a, b = rng.choice(pipes, 2, replace=False)
        return {"leaks": (Leak(f"P{a}", 0.5, 3, 18), Leak(f"P{b}", 0.5, 3, 18))}
    if kind == "one":
        return {"leaks": (Leak(f"P{rng.integers(pipes)}", float(rng.uniform(0.1, 0.9)), 3, 18),)}
    return {"demand_step": (18, 3.0)}


def main(kinds: list[str]) -> None:
    network = demo_network()
    model = SignatureModel(network)
    for kind in kinds:
        if kind == "quiet":
            print(f"quiet: {false_alarm_rate(network, 150):.1%} false alarms in 30 nights")
            continue
        bad_fit = consumption = 0
        for seed in range(500, 500 + RUNS):
            kwargs = case(kind, seed, len(network.pipes))
            nights = nightly(simulate(network, SENSORS, 25, seed=seed, hours=(2, 4), **kwargs))
            result = locate(network, nights, detect(nights.inflow_lps), model=model)
            bad_fit += result.fit_p_value < 0.01
            consumption += result.demand_probability > model.config.demand_prior
        print(f"{kind}: 'does not fit' {bad_fit}/{RUNS}, 'consumption' {consumption}/{RUNS}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["one", "two", "demand", "quiet"])
