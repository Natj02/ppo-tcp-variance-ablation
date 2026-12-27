"""Interval length and conditional SHAP checks on the 400-interval telemetry.

  unzip data/eval/proposed_telemetry.zip -d data/eval
  python evaluation/extra_checks.py

Writes results/interval_checks.csv and, in results/shap/, conditional_importance.csv,
local_attributions.csv (three example decisions, seed 0), and direction_by_policy.csv.
The duplicated queue scenario (q_high) is left out of the interval checks.
Conditional SHAP explains every interval in which the given feature is nonzero;
the pooled column uses the paper's sampling (100 background, 4,000 explained),
with and without q_high.
"""
import io, zipfile
from pathlib import Path
import numpy as np, pandas as pd, shap, torch, torch.nn as nn
from perturbation_test import FEATS, load_actor

ROOT = Path(__file__).resolve().parent.parent
COLS = ["f_" + f for f in FEATS]
KEY = ["seed", "scenario", "episode"]
BASE_RTT = {"lat_low": 50.0, "lat_high": 500.0}          # ms; 275 otherwise


def intervals(d):
    d = d[d.scenario != "q_high"].copy()
    rtt = d.scenario.map(BASE_RTT).fillna(275.0)
    ms = d.interval_s * 1e3
    win = d.groupby(KEY).interval_s.transform(lambda x: x.rolling(20).sum()) * 1e3
    ok = win.notna()
    alive = d[d.watchdog == 0]
    return pd.Series({
        "median_interval_ms": ms.median(),
        "share_shorter_than_tenth_of_base_rtt": (ms < 0.1 * rtt).mean(),
        "share_closed_by_one_acked_segment": (d.pkts_acked <= 1).mean(),
        "share_20_interval_windows_below_one_base_rtt": (win[ok] < rtt[ok]).mean(),
        "share_loss_feature_nonzero": (alive.f_loss_rate > 0).mean(),
        "share_gradient_feature_nonzero": (alive.f_latency_gradient != 0).mean(),
        "share_actions_at_limit": (d.action.abs() > 0.999).mean()})


def network(folder):
    w = torch.load(io.BytesIO(zipfile.ZipFile(folder / "final.zip").read("policy.pth")), map_location="cpu", weights_only=True)
    n = nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    for i, k in ((0, "mlp_extractor.policy_net.0"), (2, "mlp_extractor.policy_net.2"), (4, "action_net")):
        n[i].weight.data = w[k + ".weight"].float(); n[i].bias.data = w[k + ".bias"].float()
    return n.eval()


def conditional(d):
    d = d[d.watchdog == 0]
    out = {k: [] for k in ("pooled", "pooled_without_q_high", "gradient_nonzero", "loss_nonzero")}
    r1, r2 = np.random.default_rng(20260804), np.random.default_rng(20260804)
    for s in range(10):
        folder = ROOT / "models" / f"delta2.5_N20_seed{s}"
        norm, _ = load_actor(folder); net = network(folder); e = d[d.seed == s]
        for name, g, rng in (("pooled", e, r1), ("pooled_without_q_high", e[e.scenario != "q_high"], r2)):
            raw = g[COLS].to_numpy(np.float32); x = norm(raw)
            b = rng.choice(len(x), 100, replace=False); f = rng.choice(len(x), 4000, replace=False)
            ex = shap.DeepExplainer(net, torch.tensor(x[b]))
            val = lambda z: np.abs(np.asarray(ex.shap_values(torch.tensor(z), check_additivity=False)).reshape(len(z), 6)).mean(0)
            out[name].append(val(x[f]))
        out["gradient_nonzero"].append(val(x[raw[:, 0] != 0])); out["loss_nonzero"].append(val(x[raw[:, 4] > 0]))
    t = pd.DataFrame({k: np.mean(v, 0) for k, v in out.items()}, index=FEATS)
    for k in out: t[k + "_rank"] = t[k].rank(ascending=False).astype(int)
    t["seeds_ranked_first_when_loss_nonzero"] = np.bincount(np.argmax(out["loss_nonzero"], 1), minlength=6)
    return t.rename_axis("feature")


EXAMPLES = {"a": ("q_low", 5, 14), "b": ("loss_low", 0, 5), "c": ("lat_low", 5, 11)}      # scenario, episode, step


def local(d):
    """Example decisions for seed 0, and the mean SHAP value of low throughput / high latency ratio per policy."""
    d = d[d.watchdog == 0]; rows, sign = [], []
    for s in range(10):
        folder = ROOT / "models" / f"delta2.5_N20_seed{s}"
        norm, act = load_actor(folder); e = d[d.seed == s].reset_index(drop=True); raw = e[COLS].to_numpy(np.float32); x = norm(raw)
        ex = shap.DeepExplainer(network(folder), torch.tensor(x[np.random.default_rng(20260804).choice(len(x), 100, replace=False)]))
        val = lambda z: np.asarray(ex.shap_values(torch.tensor(z), check_additivity=False)).reshape(len(z), 6)
        if s == 0:
            for k, (sc, ep, st) in EXAMPLES.items():
                i = e.index[(e.scenario == sc) & (e.episode == ep) & (e.step == st)]
                out = float(act(x[i])[0]); v = val(x[i])[0]
                rows += [dict(decision=k, scenario=sc, episode=ep, step=st, base_value=float(np.ravel(ex.expected_value)[0]), actor_output=out,
                              applied_action=float(np.clip(out, -1, 1)), feature=f, raw_value=raw[i][0][j], shap=v[j]) for j, f in enumerate(FEATS)]
        g = np.random.default_rng(1).choice(len(x), 4000, replace=False); v, q = val(x[g]), raw[g]
        sign.append(dict(seed=s, mean_shap_throughput_below_half=v[q[:, 5] < 0.5, 5].mean(), mean_shap_latency_ratio_above_1_5=v[q[:, 1] >= 1.5, 1].mean()))
    return pd.DataFrame(rows).round(4), pd.DataFrame(sign).round(4)


if __name__ == "__main__":
    tel = pd.concat([pd.read_csv(ROOT / "data" / "eval" / f"proposed_seed{s}_telemetry.csv") for s in range(10)])
    a, b = intervals(tel), conditional(tel)
    l, g = local(tel)
    l.to_csv(ROOT / "results" / "shap" / "local_attributions.csv", index=False)
    g.to_csv(ROOT / "results" / "shap" / "direction_by_policy.csv", index=False)
    a.rename("value").rename_axis("quantity").to_csv(ROOT / "results" / "interval_checks.csv")
    b.to_csv(ROOT / "results" / "shap" / "conditional_importance.csv")
    print(a.round(4).to_string(), "\n"); print(b.round(3).T.to_string(), "\n"); print(l.to_string(index=False), "\n"); print(g.to_string(index=False))
