import numpy as np
import pytest
from conftest import SENSORS

from leak_locator.hydraulics import Solver
from leak_locator.locate import _zone, locate, night_covariance
from leak_locator.nightflow import detect
from leak_locator.records import nightly
from leak_locator.simulate import Leak, simulate


def analyse(network, model, sensors=SENSORS, **kwargs):
    nights = nightly(simulate(network, sensors, 25, hours=(2, 4), **kwargs))
    flow = detect(nights.inflow_lps)
    return locate(network, nights, flow, model=model), flow


@pytest.fixture(scope="module")
def found(network, model):
    leak = Leak("P32", 0.35, 2.5, 18)
    return leak, *analyse(network, model, leaks=(leak,), seed=1)


def test_leak_is_in_a_small_search_zone(found):
    leak, result, _ = found
    assert leak.pipe in result.zone
    assert result.zone_length < 0.35 * result.total_length
    assert result.fit_p_value > 0.01 and result.demand_probability < 0.05


def test_probabilities_are_consistent(network, found):
    _, result, _ = found
    p = [s.probability for s in result.pipes]
    assert sum(p) == pytest.approx(1) and p == sorted(p, reverse=True)
    assert len(p) == len(network.pipes)
    assert sum(p[: len(result.zone)]) >= 0.9 > sum(p[: len(result.zone) - 1])


def test_general_rise_in_consumption_is_flagged(network, model, found):
    result, _ = analyse(network, model, demand_step=(18, 4.0), seed=2)
    assert result.demand_probability > 0.10 > found[1].demand_probability
    assert any("consumption" in w for w in result.warnings)
    assert not found[1].warnings


def test_shifted_logger_raises_the_fit_warning(network, model):
    records = simulate(network, SENSORS, 25, (Leak("P32", 0.35, 2.5, 18),), seed=1, hours=(2, 4))
    records.pressure[-7 * 8:, 2] += 3.0  # one logger was moved uphill when the leak started
    nights = nightly(records)
    result = locate(network, nights, detect(nights.inflow_lps), model=model)
    assert result.fit_p_value < 0.01
    assert any("do not fit" in w for w in result.warnings)


def test_signature_matches_a_direct_solution(network, model):
    signature = model.signatures(2.4, 2.0)[0]
    s = Solver(network.split({"P20": 0.5}))
    demand = s.base_demand / s.base_demand.sum() * 2.4
    leak = np.zeros_like(demand)
    leak[s.node_index["@P20"]] = 2.0
    n = len(network.junctions)
    direct = s.solve(demand + leak)[0][0, :n] - s.solve(demand)[0][0, :n]
    row = model.pipe_ids.index("P20")
    np.testing.assert_allclose(signature[row], direct, atol=2e-3)
    assert (signature <= 1e-3).all()


def test_locate_refuses_unusable_input(network, model, found):
    _, _, flow = found
    with pytest.raises(ValueError, match="not in the network"):
        nights = nightly(simulate(network, SENSORS, 25, hours=(2, 4)))
        nights.sensors[0] = "XX"
        locate(network, nights, flow, model=model)
    nights = nightly(simulate(network, SENSORS, flow.onset_night + 1, hours=(2, 4)))
    with pytest.raises(ValueError, match="two nights"):
        locate(network, nights, flow, model=model)
    with pytest.raises(ValueError, match="nothing to locate"):
        locate(network, nights, detect(np.full(20, 2.0)), model=model)


def test_zone_is_the_smallest_set():
    assert sorted(_zone(np.array([0.05, 0.6, 0.31, 0.04]), 0.9)) == [1, 2]
    assert len(_zone(np.array([0.5, 0.3, 0.2]), 1.0)) == 3


def test_covariance_ignores_the_leak_step_itself():
    rng = np.random.default_rng(0)
    drop = rng.normal(0, 0.1, (400, 3))
    drop[200:] -= 5.0
    np.testing.assert_allclose(np.diag(night_covariance(drop, 200, 0.0)), 0.01, rtol=0.3)
