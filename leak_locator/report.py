"""Markdown report, SVG map and JSON output."""

from __future__ import annotations

from html import escape

import numpy as np

from .locate import LocateResult
from .network import Network
from .nightflow import NightFlowResult
from .records import Nights


def markdown(network: Network, nights: Nights, flow: NightFlowResult,
             result: LocateResult | None, map_name: str | None = None, top: int = 8) -> str:
    out = [f"# Leak report: {network.name}", ""]
    if not flow.detected:
        out += ["**No new leak detected.**", "",
                f"Night flow is steady at {flow.baseline_lps:.2f} L/s "
                f"(night-to-night scatter {flow.sigma_lps:.2f} L/s) over {len(nights.dates)} nights."]
        return "\n".join(out + _warnings(nights.warnings)) + "\n"

    margin = 1.96 * flow.leak_se_lps
    out += [
        f"**Night flow rose by {flow.leak_lps:.2f} ± {margin:.2f} L/s, about "
        f"{flow.m3_per_day:.0f} m³ per day.**", "",
        "| | |", "|---|---|",
        f"| Normal night flow | {flow.baseline_lps:.2f} L/s |",
        f"| Started around | {nights.dates[flow.onset_night]} |",
        f"| Alarm raised | {nights.dates[flow.alarm_night]} |",
    ]
    if result is None:
        return "\n".join(out + _warnings(nights.warnings)) + "\n"

    share = result.zone_length / result.total_length
    out += [
        f"| Search zone ({result.zone_level:.0%} of the probability) | {len(result.zone)} pipes, "
        f"{result.zone_length:.0f} m of {result.total_length:.0f} m ({share:.0%}) |",
        f"| Chance it is a general rise in consumption | {result.demand_probability:.0%} |",
        "", "## Where to look first", "",
        "| Rank | Pipe | From - to | Length | Probability | Running total |",
        "|---:|---|---|---:|---:|---:|",
    ]
    ends = {p.id: f"{p.start} - {p.end}" for p in network.pipes}
    total = 0.0
    for rank, p in enumerate(result.pipes[:top], start=1):
        total += p.probability
        out.append(f"| {rank} | {p.pipe} | {ends[p.pipe]} | {p.length:.0f} m | "
                   f"{p.probability:.0%} | {total:.0%} |")
    out += ["", "Probabilities assume there is one leak and it is on a pipe in the model."]
    if map_name:
        out += ["", f"![Map of the search zone]({map_name})"]
    out += ["", "## Pressure change at the loggers", "",
            f"| Logger | Measured | Expected for a leak on {result.best.pipe} |", "|---|---:|---:|"]
    out += [f"| {s} | {v:+.2f} m | {result.predicted[s]:+.2f} m |" for s, v in result.observed.items()]
    return "\n".join(out + _warnings([*nights.warnings, *result.warnings])) + "\n"


def _warnings(items: list[str]) -> list[str]:
    return ["", "## Warnings", "", *(f"- {w}" for w in items)] if items else []


def to_dict(nights: Nights, flow: NightFlowResult, result: LocateResult | None) -> dict:
    data: dict = {"detected": flow.detected, "baseline_lps": round(flow.baseline_lps, 3),
                  "warnings": [*nights.warnings, *(result.warnings if result else [])]}
    if flow.detected:
        data |= {"leak_lps": round(flow.leak_lps, 3), "m3_per_day": round(flow.m3_per_day, 1),
                 "started": nights.dates[flow.onset_night], "alarm": nights.dates[flow.alarm_night]}
    if result:
        data |= {
            "zone": result.zone, "zone_length_m": round(result.zone_length, 1),
            "demand_probability": round(result.demand_probability, 4),
            "fit_p_value": round(result.fit_p_value, 4),
            "pipes": [{"id": p.pipe, "probability": round(p.probability, 4)} for p in result.pipes],
        }
    return data


# One hue, light to dark: darker means more likely.
_RAMP = ["#c9d3dc", "#f6c9a8", "#ee9a63", "#d9652b", "#a63a0a"]


def svg_map(network: Network, result: LocateResult, true_leak: tuple[float, float] | None = None
            ) -> str:
    """Map with pipes coloured by probability. ``true_leak`` marks the answer in simulations."""
    nodes = [network.inlet, *network.junctions]
    xs, ys = np.array([n.x for n in nodes]), np.array([n.y for n in nodes])
    span = max(np.ptp(xs), np.ptp(ys), 1.0)
    scale, pad, top = 620 / span, 50, 60
    width = float(np.ptp(xs) * scale + 2 * pad)
    width = max(width, 620.0)
    height = float(np.ptp(ys) * scale + 2 * pad + top + 30)

    def at(x: float, y: float) -> tuple[float, float]:
        return pad + (x - xs.min()) * scale, top + pad + (ys.max() - y) * scale

    probability = {p.pipe: p.probability for p in result.pipes}
    zone = set(result.zone)
    peak = max(probability.values()) or 1.0
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'width="{width:.0f}" font-family="Helvetica, Arial, sans-serif" role="img" '
        f'aria-label="Pipe map coloured by leak probability">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad}" y="32" font-size="18" font-weight="bold" fill="#1f2933">'
        f'{escape(network.name)}: where to look for the leak</text>',
        f'<text x="{pad}" y="53" font-size="13" fill="#52606d">Search zone: {len(zone)} of '
        f'{len(network.pipes)} pipes, {result.zone_length:.0f} m of {result.total_length:.0f} m</text>',
    ]
    where = {n.id: at(n.x, n.y) for n in nodes}
    for p in sorted(network.pipes, key=lambda p: probability[p.id]):
        (xa, ya), (xb, yb) = where[p.start], where[p.end]
        level = 1 + min(3, int(4 * probability[p.id] / peak)) if p.id in zone else 0
        svg.append(f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" '
                   f'stroke="{_RAMP[level]}" stroke-width="{8 if level else 4}" '
                   f'stroke-linecap="round"><title>{escape(p.id)}: {probability[p.id]:.1%}</title></line>')
    for n in network.junctions:
        x, y = where[n.id]
        if n.id in result.observed:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="#1c5d99" stroke="#fff" '
                       f'stroke-width="2"/><text x="{x + 11:.1f}" y="{y - 9:.1f}" font-size="12" '
                       f'fill="#1c5d99">{escape(n.id)}</text>')
        else:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#7b8794"/>')
    x, y = where[network.inlet.id]
    svg.append(f'<rect x="{x - 8:.1f}" y="{y - 8:.1f}" width="16" height="16" fill="#1f2933"/>'
               f'<text x="{x - 8:.1f}" y="{y - 14:.1f}" font-size="12" fill="#1f2933">inlet</text>')
    legend_y = height - 24
    items = [("search zone (darker = more likely)", '<rect x="{x}" y="{y}" width="22" height="8" fill="#d9652b"/>'),
             ("pressure logger", '<circle cx="{cx}" cy="{cy}" r="7" fill="#1c5d99"/>')]
    if true_leak is not None:
        x, y = at(*true_leak)
        cross = "M{a} {b}l12 12m0 -12l-12 12"
        svg.append(f'<path d="{cross.format(a=round(x - 6, 1), b=round(y - 6, 1))}" stroke="#fff" '
                   f'stroke-width="7"/><path d="{cross.format(a=round(x - 6, 1), b=round(y - 6, 1))}" '
                   f'stroke="#111" stroke-width="3"/>')
        items.append(("true leak (simulation only)",
                      '<path d="M{x} {y2}l12 12m0 -12l-12 12" stroke="#111" stroke-width="3"/>'))
    x = float(pad)
    for label, mark in items:
        svg.append(mark.format(x=round(x, 1), y=round(legend_y - 8, 1), cx=round(x + 11, 1),
                               cy=round(legend_y - 4, 1), y2=round(legend_y - 10, 1)))
        svg.append(f'<text x="{x + 28:.1f}" y="{legend_y:.1f}" font-size="12" fill="#52606d">{label}</text>')
        x += 40 + 6.6 * len(label)
    return "\n".join([*svg, "</svg>"]) + "\n"
