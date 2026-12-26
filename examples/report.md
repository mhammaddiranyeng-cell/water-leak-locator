# Leak report: demo-district

**Night flow rose by 2.84 ± 0.14 L/s, about 245 m³ per day.**

| | |
|---|---|
| Normal night flow | 2.45 L/s |
| Started around | 2026-11-21 |
| Alarm raised | 2026-11-21 |
| Search zone (90% of the probability) | 16 pipes, 2533 m of 8274 m (31%) |
| Chance it is a general rise in consumption | 4% |

## Where to look first

| Rank | Pipe | From - to | Length | Probability | Running total |
|---:|---|---|---:|---:|---:|
| 1 | P25 | J16 - J22 | 169 m | 12% | 12% |
| 2 | P32 | J21 - J22 | 167 m | 12% | 24% |
| 3 | P17 | J10 - J16 | 165 m | 7% | 31% |
| 4 | P35 | J22 - J28 | 145 m | 7% | 38% |
| 5 | P23 | J15 - J16 | 161 m | 6% | 44% |
| 6 | P34 | J22 - J23 | 144 m | 6% | 50% |
| 7 | P24 | J15 - J21 | 151 m | 5% | 56% |
| 8 | P33 | J21 - J27 | 162 m | 5% | 61% |

Probabilities assume there is one leak and it is on a pipe in the model.

![Map of the search zone](map.svg)

## Pressure change at the loggers

| Logger | Measured | Expected for a leak on P25 |
|---|---:|---:|
| J35 | -0.66 m | -0.62 m |
| J31 | -0.65 m | -0.60 m |
| J6 | -0.66 m | -0.61 m |
| J2 | -0.46 m | -0.44 m |
| J25 | -0.55 m | -0.53 m |
| J3 | -0.60 m | -0.56 m |
