"""Perturbation (faithfulness) test across all ten variance-penalized policies.

  unzip data/eval/proposed_telemetry.zip -d data/eval
  python evaluation/perturbation_test.py

For each policy, 2,000 states are drawn from its evaluation telemetry and the
highest- and lowest-ranked features are permuted 20 times. Reports the mean
absolute change in the raw actor output and in the applied action (clipped to
[-1, 1]), with 95% t intervals over the ten policies. The actor is evaluated in
NumPy and checked against the logged actions, so PyTorch is not needed.
"""
import collections, io, pickle, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SEEDS = range(10)
FEATS = ["latency_gradient", "latency_ratio", "sending_ratio", "cwnd_norm", "loss_rate", "tput_norm"]


class _Stub:
    def __setstate__(self, s): self.__dict__.update(s if isinstance(s, dict) else {})

class _Norm(pickle.Unpickler):
    def find_class(self, m, n):
        if m.split(".")[0] == "numpy" and n in ("_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"):
            return super().find_class(m, n)
        return type(n, (_Stub,), {"__init__": lambda s, *a, **k: None})

def load_actor(folder):
    z = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(folder / "final.zip").read("policy.pth")))
    root = z.namelist()[0].split("/")[0]
    class U(pickle.Unpickler):
        def find_class(self, m, n):
            if n == "_rebuild_tensor_v2":
                return lambda s, o, size, st, *a: np.lib.stride_tricks.as_strided(s[o:], size, [4 * x for x in st]).copy()
            if n == "OrderedDict": return collections.OrderedDict
            if n == "FloatStorage": return n
            raise pickle.UnpicklingError(n)
        def persistent_load(self, p): return np.frombuffer(z.read(f"{root}/data/{p[2]}"), np.float32)
    w = U(io.BytesIO(z.read(f"{root}/data.pkl"))).load()
    v = _Norm(open(folder / "vecnorm.pkl", "rb")).load(); r = v.obs_rms
    norm = lambda x: np.clip((x - r.mean) / np.sqrt(r.var + v.epsilon), -v.clip_obs, v.clip_obs).astype(np.float32)
    def act(x):
        for i in (0, 2):
            x = np.tanh(x @ w[f"mlp_extractor.policy_net.{i}.weight"].T + w[f"mlp_extractor.policy_net.{i}.bias"])
        return (x @ w["action_net.weight"].T + w["action_net.bias"]).ravel()
    return norm, act

def faithfulness(tel, models, n=2000, reps=20):
    top, bottom = ["tput_norm", "latency_ratio"], ["cwnd_norm", "loss_rate"]      # pooled SHAP order
    out = []
    for s in SEEDS:
        norm, act = load_actor(models / f"delta2.5_N20_seed{s}"); d = tel[tel.seed == s]
        X = norm(d[["f_" + f for f in FEATS]].to_numpy(np.float32)); a = np.clip(act(X), -1, 1)
        nxt = d.step.to_numpy()[1:] == d.step.to_numpy()[:-1] + 1
        assert np.median(np.abs(a[:-1] - d.action.to_numpy()[1:])[nxt]) < 1e-4, "actor does not match logged actions"
        x = X[np.random.default_rng(7).choice(len(X), n, replace=False)]; b = act(x); rng = np.random.default_rng(100 + s)
        row = dict(seed=s)
        for name, fs in dict(top1=top[:1], bottom1=bottom[:1], top2=top, bottom2=bottom).items():
            raw, exe = [], []
            for _ in range(reps):
                y = x.copy()
                for f in fs: y[:, FEATS.index(f)] = rng.permutation(y[:, FEATS.index(f)])
                q = act(y); raw.append(np.abs(q - b).mean()); exe.append(np.abs(np.clip(q, -1, 1) - np.clip(b, -1, 1)).mean())
            row[name], row[name + "_applied"] = np.mean(raw), np.mean(exe)
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    tel = pd.concat([pd.read_csv(ROOT / "data" / "eval" / f"proposed_seed{s}_telemetry.csv") for s in SEEDS]).query("watchdog==0")
    r = faithfulness(tel, ROOT / "models")
    h = stats.t.ppf(.975, len(r) - 1) / len(r) ** .5
    t = pd.DataFrame([[c, r[c].mean(), r[c].mean() - h * r[c].std(), r[c].mean() + h * r[c].std()] for c in r if c != "seed"],
                     columns=["perturbed", "mean_abs_change", "ci95_low", "ci95_high"])
    out = ROOT / "results" / "shap"; out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "perturbation_per_seed.csv", index=False); t.to_csv(out / "perturbation_summary.csv", index=False)
    print(t.round(3).to_string(index=False))
