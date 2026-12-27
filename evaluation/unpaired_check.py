"""Repeat the paper's paired t-tests as unpaired Welch tests.

  python evaluation/unpaired_check.py

Seed s means the same ns-3 random seeds for every protocol and, for PPO, the policy
trained with seed s. Episodes are averaged within each seed and condition first.
Holm families match the paper: 15 overall and 105 per-condition tests.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
METRICS = ["goodput_mbps", "drop_rate_pct", "rtt_ms", "jitter_ms", "tput_cv"]


def holm(p):
    p = np.asarray(p); i = np.argsort(p); r = np.empty(len(p))
    r[i] = np.minimum(1, np.maximum.accumulate(p[i] * (len(p) - np.arange(len(p))))); return r


if __name__ == "__main__":
    d = pd.read_csv(ROOT / "results" / "nolimit_episodes.csv")
    runs = d.pivot(index=["seed", "scenario", "episode"], columns="variant", values="ns3_run")
    assert (runs.nunique(axis=1) == 1).all(), "protocols do not share ns-3 seeds"
    s = d.groupby(["variant", "scenario", "seed"])[METRICS].mean().reset_index()
    s = pd.concat([s, s.groupby(["variant", "seed"])[METRICS].mean().reset_index().assign(scenario="OVERALL")])
    rows = []
    for sc in s.scenario.unique():
        for c in ("vanilla", "cubic", "bbr"):
            for m in METRICS:
                x, y = (s[(s.scenario == sc) & (s.variant == v)].sort_values("seed")[m].to_numpy() for v in ("proposed", c))
                w = stats.ttest_ind(x, y, equal_var=False); ci = w.confidence_interval()
                rows.append(dict(scenario=sc, comparator=c, metric=m, mean_diff=x.mean() - y.mean(), welch_ci_low=ci.low, welch_ci_high=ci.high,
                                 p_paired=stats.ttest_rel(x, y).pvalue, p_welch=w.pvalue))
    r = pd.DataFrame(rows)
    for k in ("paired", "welch"):
        r["p_holm_" + k] = 0.0
        for f in (r.scenario == "OVERALL", r.scenario != "OVERALL"): r.loc[f, "p_holm_" + k] = holm(r.loc[f, "p_" + k])
    r["same_conclusion"] = (r.p_holm_paired < 0.05) == (r.p_holm_welch < 0.05)
    r.to_csv(ROOT / "results" / "unpaired_check.csv", index=False)
    print(r[r.scenario == "OVERALL"].round(4).to_string(index=False)); print("same conclusion in", int(r.same_conclusion.sum()), "of", len(r), "tests")
