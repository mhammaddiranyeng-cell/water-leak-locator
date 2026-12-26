# water-leak-locator

[![CI](https://github.com/mhammaddiranyeng-cell/water-leak-locator/actions/workflows/ci.yml/badge.svg)](https://github.com/mhammaddiranyeng-cell/water-leak-locator/actions/workflows/ci.yml)

**Notice a new leak in a water district from its night flow, then rank the pipes to check first, using a handful of pressure loggers.**

![Map of a simulated district: the search zone covers 16 of 52 pipes and contains the true leak](examples/map.svg)

## The problem

Water networks lose a large part of what they pump, and most of it leaks underground without anyone seeing it. That is expensive everywhere and worse where water is desalinated, as in the Gulf, or rationed, as in Lebanon. Crews find leaks by walking the streets with listening equipment, which is slow when the only clue is "somewhere in this district".

Many utilities already have what is needed to narrow it down: a flow meter at the district inlet, a few pressure loggers and a pipe model. This project combines the three.

## How it works

```mermaid
flowchart LR
    A[Inlet flow] --> B[Night flow<br/>02:00 - 04:00]
    B --> C{CUSUM:<br/>lasting rise?}
    C -- yes --> D[Leak size<br/>and start date]
    E[Pressure loggers] --> F[Pressure change<br/>before / after]
    G[Pipe model] --> H[Hydraulic solver:<br/>a leak on every pipe]
    D --> H
    F --> I[Bayesian<br/>comparison]
    H --> I
    I --> J[Ranked pipes,<br/>search zone, map]
```

1. **Is there a leak?** At night most customers sleep, so most of the flow is leakage. A CUSUM test on the night flow catches a lasting rise, and a change-point estimate gives its size and start date.
2. **What would each leak look like?** A leak lowers the pressure around it. The solver computes the expected drop at every logger for a leak on every pipe. It uses the global gradient method with Hazen-Williams losses and solves the scenarios in batches.
3. **Which pipe fits?** The measured drop is compared with every prediction. The comparison allows for logger noise and night-to-night use (estimated from the data), for pipe roughness and leak size that are not known exactly, and for the position along the pipe. The result is a probability per pipe and the smallest set of pipes that holds 90% of it.
4. **Is it a leak at all?** "Everyone is using more water" competes as an extra explanation, and you get a warning when it fits too.

Pressures are read relative to the inlet and compared before and after. Supply pressure swings, logger offsets and wrong ground levels therefore cancel out.

## Quick start

```bash
git clone https://github.com/mhammaddiranyeng-cell/water-leak-locator.git
cd water-leak-locator
pip install -r requirements.txt
python -m leak_locator demo --out demo
```

The demo simulates four weeks in a made-up district of 36 junctions and 8.3 km of pipe, with a hidden leak, and analyzes the data. From [the report](examples/report.md):

> **Night flow rose by 2.84 ± 0.14 L/s, about 245 m³ per day.**
>
> | | |
> |---|---|
> | Normal night flow | 2.45 L/s |
> | Started around | 2026-11-21 |
> | Alarm raised | 2026-11-21 |
> | Search zone (90% of the probability) | 16 pipes, 2533 m of 8274 m (31%) |
> | Chance it is a general rise in consumption | 4% |
>
> **Where to look first**
>
> | Rank | Pipe | From - to | Length | Probability | Running total |
> |---:|---|---|---:|---:|---:|
> | 1 | P25 | J16 - J22 | 169 m | 12% | 12% |
> | 2 | P32 | J21 - J22 | 167 m | 12% | 24% |
> | 3 | P17 | J10 - J16 | 165 m | 7% | 31% |

The simulated leak was on **P32**. The tool ranked it second of 52 pipes.

### With your own data

```bash
python -m leak_locator place network.inp -n 6                     # where to install the loggers
python -m leak_locator analyze network.inp loggers.csv --map map.svg --report report.md
```

- **Network**: JSON like [examples/network.json](examples/network.json), or an EPANET `.inp` file in metric units. The file must describe one district with one inlet. Pumps, valves, tanks and closed pipes are refused with an error, because ignoring them would give wrong answers.
- **Loggers**: a CSV like [examples/loggers.csv](examples/loggers.csv) with the columns `timestamp, inflow_lps, inlet_m`, then one pressure column per logger, named after its junction. Empty cells are fine.
- The first 14 nights must be free of new leaks. Change this with `--baseline-nights`.

## Does it work?

40 random leaks per row, in simulated districts whose real pipe roughness, customer use and logger offsets differ from the model. Loggers are placed with `place`.

| Loggers | Leak | Typical error | Rule of thumb* | True pipe inside the 90% zone | Typical zone |
|---:|---:|---:|---:|---:|---:|
| 6 | 1 L/s | 246 m | 391 m | 98% | 54% of the pipe length |
| 6 | 2 L/s | 118 m | 370 m | 100% | 18% |
| 6 | 4 L/s | **59 m** | 360 m | 100% | **6%** |
| 3 | 2 L/s | 208 m | 551 m | 100% | 32% |
| 10 | 2 L/s | 94 m | 240 m | 98% | 9% |

\* Go to the logger whose pressure dropped most. Errors are medians, measured along the pipes. District: 8.3 km of pipe.

All of these leaks were detected, typically on the first or second night. A 1 L/s leak loses about 86 m³ a day and is close to the limit of what six loggers can place in this district.

Checks on the warnings, with six loggers (`python examples/check_warnings.py`):

| Situation | Result |
|---|---|
| No leak, 30 nights | false alarm in 5 of 150 districts |
| Consumption rose everywhere, no leak | warning shown in 21 of 24 |
| Real single leak | the same warning shown needlessly in 5 of 24 |

Reproduce the first table with `python -m leak_locator benchmark --loggers 6 --sizes 1 2 4` and `--loggers 3 10 --sizes 2`. It takes several minutes.

## Limits

- All results come from simulated data. The simulator and the analysis share the same hydraulic equations, so expect larger errors in a real district.
- It finds **new** leaks. A leak that was already there during the baseline nights is part of "normal".
- One leak at a time. With two leaks at once, the "pressures do not fit" warning appeared in only 6 of 24 runs; in the others the ranking was wrong or incomplete without saying so.
- Leaks on neighbouring pipes can look the same to the loggers. That is why the output is a zone to search and not a single point.
- Night use is assumed not to depend on pressure, and the model must have the right pipes and diameters.

## Project layout

| Module | Purpose |
|---|---|
| `network.py` | Pipe network, JSON and EPANET `.inp` import |
| `hydraulics.py` | Batched steady-state solver with pressure-dependent leaks |
| `records.py` | Logger CSV, night averages, frozen or gappy loggers |
| `nightflow.py` | CUSUM alarm, leak size and start date |
| `locate.py` | Pressure signatures and Bayesian ranking of the pipes |
| `placement.py` | Greedy choice of logger positions |
| `simulate.py`, `benchmark.py` | Synthetic districts and scoring against the truth |
| `report.py`, `cli.py` | Markdown, JSON, SVG map, command line |

## Tests

```bash
pytest -q -n auto
```

The solver tests check the mass balance at every junction and the head-loss formula on every pipe. Other tests cover the file imports, bad input, the false-alarm rate, the warnings and full runs from simulated data to the report.

## Tech

Python · NumPy · SciPy · hydraulic modelling · Bayesian inference · CUSUM · pytest · GitHub Actions

## License

MIT
