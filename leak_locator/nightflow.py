"""Has a leak started? CUSUM on the minimum night flow, then a change-point estimate.

When people sleep, most of what still enters the district is leakage. A new leak lifts the
night flow and keeps it there, which a CUSUM picks up long before a fixed threshold does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NightFlowResult:
    detected: bool
    baseline_lps: float  # mean night flow before the change
    sigma_lps: float  # night-to-night scatter
    alarm_night: int | None  # index of the night on which the CUSUM crossed its limit
    onset_night: int | None  # index of the first night with the leak
    leak_lps: float
    leak_se_lps: float
    cusum: np.ndarray

    @property
    def m3_per_day(self) -> float:
        return self.leak_lps * 86.4


def detect(night_flow: np.ndarray, baseline_nights: int = 14, k: float = 0.5, h: float = 8.0
           ) -> NightFlowResult:
    """Look for a lasting rise after the first ``baseline_nights`` nights.

    ``k`` and ``h`` are the usual CUSUM allowance and limit, in standard deviations.
    """
    x = np.asarray(night_flow, float)
    if baseline_nights < 5:
        raise ValueError("at least 5 baseline nights are needed to know what normal looks like")
    if len(x) <= baseline_nights:
        raise ValueError(f"need more than {baseline_nights} usable nights, got {len(x)}")
    base = x[:baseline_nights]
    mean = float(base.mean())
    # A floor of 1% of the flow stops a suspiciously quiet baseline from causing alarms.
    sigma = max(float(base.std(ddof=1)), 0.01 * abs(mean), 1e-6)

    cusum = np.zeros(len(x))
    alarm = None
    for i in range(baseline_nights, len(x)):
        cusum[i] = max(0.0, cusum[i - 1] + (x[i] - mean) / sigma - k)
        if alarm is None and cusum[i] > h:
            alarm = i
    if alarm is None:
        return NightFlowResult(False, mean, sigma, None, None, 0.0, 0.0, cusum)

    # Best split of the series into "before" and "after": least squares with two means.
    def cost(t: int) -> float:
        return float(((x[:t] - x[:t].mean()) ** 2).sum() + ((x[t:] - x[t:].mean()) ** 2).sum())

    onset = min(range(baseline_nights, alarm + 1), key=cost)
    before, after = x[:onset], x[onset:]
    pooled = np.concatenate([before - before.mean(), after - after.mean()])
    scatter = float(np.sqrt((pooled**2).sum() / max(len(x) - 2, 1)))
    leak = float(after.mean() - before.mean())
    se = scatter * float(np.sqrt(1 / len(before) + 1 / len(after)))
    return NightFlowResult(True, float(before.mean()), sigma, alarm, onset, leak, se, cusum)
