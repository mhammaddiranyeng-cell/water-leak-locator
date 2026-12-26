"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .hydraulics import ConvergenceError
from .locate import LocateConfig, locate
from .network import Network, demo_network, load_network
from .nightflow import detect
from .placement import place
from .records import load_records, nightly
from .report import markdown, svg_map, to_dict
from .simulate import Leak, simulate

DEMO_LEAK = Leak("P32", 0.35, 2.5, 20)


def _analyze(network: Network, loggers: Path, args: argparse.Namespace,
             true_leak: tuple[float, float] | None = None) -> int:
    nights = nightly(load_records(loggers), *args.window)
    flow = detect(nights.inflow_lps, args.baseline_nights)
    result = None
    if flow.detected:
        after = len(nights.dates) - flow.onset_night
        if not nights.sensors:
            nights.warnings.append("no usable pressure loggers, so the leak cannot be located")
        elif after < 2:
            nights.warnings.append("only one night since the leak started; run again tomorrow to locate it")
        else:
            result = locate(network, nights, flow, LocateConfig(roughness_cv=args.roughness_cv))
    if args.map and result:
        args.map.write_text(svg_map(network, result, true_leak), encoding="utf-8")
    text = markdown(network, nights, flow, result, args.map.name if args.map and result else None)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(json.dumps(to_dict(nights, flow, result), indent=2) if args.json else text)
    return 0


def _demo(args: argparse.Namespace) -> int:
    network = demo_network()
    folder: Path = args.out
    folder.mkdir(parents=True, exist_ok=True)
    sensors = [s.sensor for s in place(network, 6)]
    (folder / "network.json").write_text(network.to_json() + "\n", encoding="utf-8")
    simulate(network, sensors, 28, (DEMO_LEAK,), seed=args.seed).save(folder / "loggers.csv")
    args.map, args.report = folder / "map.svg", folder / "report.md"
    pipe = next(p for p in network.pipes if p.id == DEMO_LEAK.pipe)
    (xa, ya), (xb, yb) = network.position(pipe.start), network.position(pipe.end)
    f = DEMO_LEAK.fraction
    code = _analyze(network, folder / "loggers.csv", args, (xa + f * (xb - xa), ya + f * (yb - ya)))
    print(f"The simulated leak is on {pipe.id}. Files are in {folder}/", file=sys.stderr)
    return code


def _place(args: argparse.Namespace) -> int:
    network = load_network(args.network)
    steps = place(network, args.count, args.leak, fixed=tuple(args.fixed))
    print("| # | Junction | Expected distance error |\n|---:|---|---:|")
    for i, s in enumerate(steps, start=1):
        print(f"| {i} | {s.sensor} | {s.expected_error_m:.0f} m |")
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    from . import benchmark as bench

    network = load_network(args.network) if args.network else demo_network()
    order = [s.sensor for s in place(network, max(args.loggers))]
    rows = bench.run(network, {str(k): order[:k] for k in args.loggers}, args.sizes, args.trials)
    print("| Loggers | Leak | Found | Nights to alarm | Typical error | Logger with the biggest drop "
          "| Leak inside 90% zone | Zone size |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, size, s in rows:
        print(f"| {name} | {size:g} L/s | {s.detected:.0%} | {s.delay_nights:.0f} | {s.error_m:.0f} m | "
              f"{s.simple_error_m:.0f} m | {s.in_zone:.0%} | {s.zone_share:.0%} of pipes |")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="leak-locator", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    def analysis_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--baseline-nights", type=int, default=14, help="leak-free nights at the start")
        p.add_argument("--window", type=float, nargs=2, default=(2.0, 4.0), metavar=("START", "END"),
                       help="quiet hours (default 2 4)")
        p.add_argument("--roughness-cv", type=float, default=0.10,
                       help="how uncertain pipe roughness is (default 0.10)")
        p.add_argument("--json", action="store_true", help="print JSON instead of Markdown")

    a = sub.add_parser("analyze", help="look for a leak in logger data and locate it")
    a.add_argument("network", type=Path, help="network.json or an EPANET .inp file")
    a.add_argument("loggers", type=Path, help="CSV: timestamp, inflow_lps, inlet_m, <junctions>")
    a.add_argument("--report", type=Path, help="also write the Markdown report here")
    a.add_argument("--map", type=Path, help="write an SVG map here")
    analysis_options(a)
    a.set_defaults(run=lambda args: _analyze(load_network(args.network), args.loggers, args))

    d = sub.add_parser("demo", help="simulate a district with a hidden leak and analyze it")
    d.add_argument("--out", type=Path, default=Path("demo"))
    d.add_argument("--seed", type=int, default=1)
    analysis_options(d)
    d.set_defaults(run=_demo)

    p = sub.add_parser("place", help="choose where to install the loggers")
    p.add_argument("network", type=Path)
    p.add_argument("-n", "--count", type=int, default=6)
    p.add_argument("--leak", type=float, default=2.0, help="leak size to design for, L/s")
    p.add_argument("--fixed", nargs="*", default=[], help="junctions that already have a logger")
    p.set_defaults(run=_place)

    b = sub.add_parser("benchmark", help="score the method on random simulated leaks")
    b.add_argument("--network", type=Path)
    b.add_argument("--loggers", type=int, nargs="+", default=[3, 6, 10])
    b.add_argument("--sizes", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    b.add_argument("--trials", type=int, default=40)
    b.set_defaults(run=_benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError, ConvergenceError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
