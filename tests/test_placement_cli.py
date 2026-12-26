import json
import xml.etree.ElementTree as ET

import pytest
from conftest import SENSORS

from leak_locator.benchmark import run_trial, summarise
from leak_locator.cli import main
from leak_locator.placement import place
from leak_locator.simulate import Leak, simulate


def test_placement_matches_the_layout_used_in_the_tests(network):
    steps = place(network, 6)
    assert [s.sensor for s in steps] == SENSORS
    errors = [s.expected_error_m for s in steps]
    assert errors == sorted(errors, reverse=True)


def test_existing_loggers_are_kept(network):
    assert [s.sensor for s in place(network, 3, fixed=("J20", "J21"))][:2] == ["J20", "J21"]
    with pytest.raises(ValueError, match="fixed"):
        place(network, 1, fixed=("J20", "J21"))
    with pytest.raises(ValueError, match="between 1 and"):
        place(network, 0)


def test_demo_then_analyze(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path / "d")]) == 0
    demo = capsys.readouterr().out
    assert "Night flow rose by" in demo and "| 1 | P" in demo
    ET.parse(tmp_path / "d" / "map.svg")
    args = ["analyze", str(tmp_path / "d/network.json"), str(tmp_path / "d/loggers.csv"), "--json"]
    assert main(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["detected"] and data["started"] == "2026-11-21" and "P32" in data["zone"]


def test_quiet_district_and_inflow_only_data(network, tmp_path, capsys):
    (tmp_path / "n.json").write_text(network.to_json())
    simulate(network, SENSORS, 20, hours=(2, 4), seed=5).save(tmp_path / "quiet.csv")
    assert main(["analyze", str(tmp_path / "n.json"), str(tmp_path / "quiet.csv")]) == 0
    assert "No new leak detected" in capsys.readouterr().out
    simulate(network, [], 20, (Leak("P9", 0.5, 3, 16),), hours=(2, 4)).save(tmp_path / "flow.csv")
    assert main(["analyze", str(tmp_path / "n.json"), str(tmp_path / "flow.csv")]) == 0
    assert "cannot be located" in capsys.readouterr().out


def test_errors_go_to_stderr_with_code_2(tmp_path, capsys):
    assert main(["analyze", "missing.json", "missing.csv"]) == 2
    assert "error:" in capsys.readouterr().err


def test_simulator_rejects_unknown_pipes(network):
    with pytest.raises(ValueError, match="unknown pipe"):
        simulate(network, SENSORS, 1, (Leak("P999", 0.5, 1, 0),))


def test_benchmark_beats_the_biggest_drop_rule(network, model):
    s = summarise([run_trial(network, SENSORS, 3.0, seed, model) for seed in range(6)])
    assert s.detected == 1.0
    assert s.error_m < 250 and s.error_m < s.simple_error_m
    assert s.in_zone >= 0.5
