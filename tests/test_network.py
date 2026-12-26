from dataclasses import replace

import pytest

from leak_locator.network import (Inlet, Junction, Network, NetworkError, Pipe, load_network,
                                  parse_inp)

INP = """
[TITLE]
small
[JUNCTIONS]
;ID Elev Demand
 A  10   3.6 ; comment
 B  12   7.2
[RESERVOIRS]
 R  60
[PIPES]
 P1 R A 500 150 120 0 Open
 P2 A B 300 100 110
[COORDINATES]
 R 0 0
 A 500 0
 B 500 300
[OPTIONS]
 Units CMH
 Headloss H-W
"""


def test_json_round_trip(network, tmp_path):
    path = tmp_path / "n.json"
    path.write_text(network.to_json())
    assert load_network(path) == network


def test_inp_import_converts_units(tmp_path):
    path = tmp_path / "small.inp"
    path.write_text(INP)
    net = load_network(path)
    assert [j.demand_lps for j in net.junctions] == pytest.approx([1.0, 2.0])
    assert net.inlet == Inlet("R", 0, 0, 60)
    assert net.pipes[1] == Pipe("P2", "A", "B", 300, 100, 110)


def test_inp_demands_section_replaces_junction_demand():
    net = parse_inp(INP + "[DEMANDS]\n A 1.8\n A 1.8\n B 3.6\n")
    assert [j.demand_lps for j in net.junctions] == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize("change, message", [
    (("Units CMH", "Units GPM"), "GPM"),
    (("Headloss H-W", "Headloss D-W"), "Hazen"),
    (("[OPTIONS]", "[PUMPS]\n X A B HEAD 1\n[OPTIONS]"), "PUMPS"),
    (("[OPTIONS]", "[TANKS]\n T 1 2 3 4 5\n[OPTIONS]"), "TANKS"),
    (("0 Open", "0 Closed"), "closed"),
    (("[OPTIONS]", "[STATUS]\n P2 Closed\n[OPTIONS]"), "closed"),
    ((" R  60", " R  60\n R2 50"), "exactly one"),
    (("P2 A B 300", "P2 A B abc"), "could not read"),
])
def test_inp_refuses_what_it_cannot_model(change, message):
    with pytest.raises(NetworkError, match=message):
        parse_inp(INP.replace(*change))


def _net(junctions=("A", "B"), pipes=(("P1", "R", "A"), ("P2", "A", "B"))):
    return Network("t", Inlet("R", 0, 0, 50), tuple(Junction(j, 0, 0, 0, 1) for j in junctions),
                   tuple(Pipe(i, a, b, 100, 100) for i, a, b in pipes))


@pytest.mark.parametrize("kwargs, message", [
    ({"junctions": ("A", "A")}, "unique"),
    ({"pipes": (("P1", "R", "A"),)}, "not connected.*B"),
    ({"pipes": (("P1", "R", "A"), ("P2", "A", "Z"))}, "unknown node Z"),
    ({"pipes": (("P1", "R", "A"), ("P1", "A", "B"))}, "unique"),
    ({"pipes": (("P1", "R", "A"), ("P2", "A", "B"), ("P3", "B", "B"))}, "starts and ends"),
])
def test_invalid_networks_are_rejected(kwargs, message):
    with pytest.raises(NetworkError, match=message):
        _net(**kwargs)


def test_zero_diameter_is_rejected():
    net = _net()
    with pytest.raises(NetworkError, match="positive"):
        replace(net, pipes=(replace(net.pipes[0], diameter_mm=0), net.pipes[1]))


def test_broken_json_gives_a_clear_error(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"inlet": {}}')
    with pytest.raises(NetworkError, match="bad.json"):
        load_network(path)


def test_split_keeps_length_and_sits_at_the_fraction():
    net = _net().split({"P2": 0.25})
    assert net.total_length == pytest.approx(200)
    ids, d = net.node_distances()
    assert d[ids.index("@P2"), ids.index("A")] == pytest.approx(25)
    assert d[ids.index("@P2"), ids.index("R")] == pytest.approx(125)
