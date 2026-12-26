import numpy as np
import pytest

from leak_locator.hydraulics import Solver
from leak_locator.network import Inlet, Junction, Network, Pipe


def loss(q_lps, length, d_mm, c):
    return 10.667 * length * (q_lps / 1000) ** 1.852 / (c**1.852 * (d_mm / 1000) ** 4.871)


def test_single_pipe_matches_the_formula():
    net = Network("t", Inlet("R", 0, 0, 50), (Junction("A", 0, 0, 5, 10),),
                  (Pipe("P", "R", "A", 1000, 150, 120),))
    head, flow = Solver(net).solve([10.0])
    assert flow[0, 0] == pytest.approx(10)
    assert 50 - head[0, 0] == pytest.approx(loss(10, 1000, 150, 120), abs=1e-6)


def test_parallel_pipes_share_flow_by_the_formula():
    net = Network("t", Inlet("R", 0, 0, 50), (Junction("A", 0, 0, 5, 10),),
                  (Pipe("P", "R", "A", 1000, 150, 120), Pipe("Q", "A", "R", 1000, 100, 120)))
    _, flow = Solver(net).solve([10.0])
    ratio = (150 / 100) ** (4.871 / 1.852)
    assert flow[0, 0] / -flow[0, 1] == pytest.approx(ratio, rel=1e-5)


@pytest.mark.parametrize("factor", [0.0, 0.05, 1.0, 1.8])
def test_mass_and_energy_balance_in_the_demo_district(network, factor):
    s = Solver(network)
    head, flow = s.solve(s.base_demand * factor)
    index = {**s.node_index, "INLET": -1}
    heads = np.append(head[0], network.inlet.head)
    net_in = np.zeros(len(heads))
    for k, p in enumerate(network.pipes):
        a, b = index[p.start], index[p.end]
        net_in[a] -= flow[0, k]
        net_in[b] += flow[0, k]
        expected = np.sign(flow[0, k]) * loss(abs(flow[0, k]), p.length, p.diameter_mm, p.roughness)
        assert heads[a] - heads[b] == pytest.approx(expected, abs=1e-4)
    np.testing.assert_allclose(net_in[:-1], s.base_demand * factor, atol=1e-4)


def test_emitter_flow_follows_pressure_and_is_supplied_by_the_inlet(network):
    s = Solver(network)
    emitter = np.zeros(len(s.node_ids))
    emitter[20] = 0.4
    head, flow = s.solve(s.base_demand * 0.2, emitter=emitter)
    leak = s.leak_flow(head, emitter)[0]
    assert leak[20] == pytest.approx(0.4 * np.sqrt(head[0, 20] - s.elevation[20]))
    assert flow[0, 0] == pytest.approx(s.base_demand.sum() * 0.2 + leak.sum(), abs=1e-4)


def test_batch_and_warm_start_give_the_same_answer(network):
    s = Solver(network)
    demands = np.array([s.base_demand * f for f in (0.2, 1.0, 1.5)])
    together, _ = s.solve(demands, inlet_head=np.array([75.0, 74.0, 76.0]))
    warm = s.solve(demands[0])
    for k, h in enumerate((75.0, 74.0, 76.0)):
        alone, _ = s.solve(demands[k], inlet_head=h, start=warm)
        np.testing.assert_allclose(alone[0], together[k], atol=1e-5)


def test_splitting_a_pipe_does_not_change_the_heads(network):
    s, r = Solver(network), Solver(network.split({p.id: 0.3 for p in network.pipes}))
    a, _ = s.solve(s.base_demand)
    b, _ = r.solve(r.base_demand)
    np.testing.assert_allclose(b[0, : len(s.node_ids)], a[0], atol=1e-4)
