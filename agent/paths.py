"""Folder locations. Set NS3_DIR to your ns-3.40 folder before running simulations."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NS3 = Path(os.environ.get("NS3_DIR", ROOT / "ns-3.40"))

SIM_DIR = NS3 / "contrib" / "opengym" / "examples" / "rl-cc-train"
PROGRAM = SIM_DIR.name

DATA_TRAIN = ROOT / "data" / "train"
DATA_EVAL = ROOT / "data" / "eval"
DATA_SWEEP = ROOT / "data" / "sweep"
MODELS = ROOT / "models"
TABLES = ROOT / "results" / "tables"
SHAP_OUT = ROOT / "results" / "shap"
STATS = ROOT / "results" / "stats"
MONITOR = ROOT / "logs" / "monitor"
TB = ROOT / "logs" / "tb"
CONFIGS = ROOT / "configs"

for _d in (DATA_TRAIN, DATA_EVAL, DATA_SWEEP, MODELS,
           TABLES, SHAP_OUT, STATS, MONITOR, TB, CONFIGS):
    _d.mkdir(parents=True, exist_ok=True)


def assert_fork():
    if not SIM_DIR.exists():
        raise RuntimeError(f"{SIM_DIR} missing: copy the files in simulator/ there (see README)")


def find_binary() -> Path:
    """Locate the built rl-cc-train executable."""
    hits = sorted((NS3 / "build").rglob(f"*{PROGRAM}*"))
    hits = [h for h in hits if h.is_file() and os.access(h, os.X_OK)]
    if not hits:
        raise RuntimeError(f"no built binary for {PROGRAM}; run ./ns3 build {PROGRAM}")
    return hits[0]
