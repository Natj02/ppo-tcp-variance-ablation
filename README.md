# PPO-based TCP congestion control with a throughput-variance penalty

Code, trained models, and data for a study that tests whether a throughput-variance
penalty makes a PPO congestion controller more stable. Two agents, identical except
for the penalty, are compared with each other and with TCP CUBIC and TCP BBR in ns-3.
The models were first trained for the first author's master's thesis.

## Contents

| Folder | What it holds |
|---|---|
| `simulator/` | ns-3 simulation and C++ TCP agent used for training |
| `simulator/goodput_logging/` | Simulator used for the reported evaluation (Table III, Fig. 2) |
| `simulator/window_logging/` | Same simulator with congestion window logging (Fig. 3) |
| `simulator/patches/` | NumPy 2 fix for ns3-gym |
| `agent/` | Gym environment, training, reward screening, and SHAP analysis |
| `evaluation/full_length/` | Full-length runs, statistics, and figures |
| `evaluation/perturbation_test.py` | Perturbation test across the ten penalized policies |
| `evaluation/extra_checks.py` | Interval lengths, SHAP importance when a feature is nonzero, and example decisions |
| `evaluation/unpaired_check.py` | Paired tests repeated as unpaired Welch tests |
| `models/` | Final models: `delta2.5_N20_seed*` (with penalty) and `delta0_N20_seed*` (without) |
| `data/` | Reward screening runs and the evaluation telemetry used for SHAP |
| `results/` | Final results as CSV files (`nolimit_*` are the full-length runs) |
| `results/first_400_intervals/` | Comparison over the agent's first 400 intervals |
| `figures/` | Figures used in the paper, plus the training curves |

## Requirements

- ns-3.40 with the ns3-gym (opengym) module
- The Python packages listed in `env-lock.txt`

## Build

1. Copy the `.cc` and `.h` files directly inside `simulator/` to
   `contrib/opengym/examples/rl-cc-train/` in ns-3.40.
2. Copy only the `rl-cc-train` block from `simulator/opengym_examples_CMakeLists.txt`
   into `contrib/opengym/examples/CMakeLists.txt`.
3. Apply the ns3-gym fix described in `simulator/patches/README.txt`.
4. Build ns-3 and set its location:

```bash
cd <ns-3.40>
./ns3 build
export NS3_DIR=$(pwd)
```

To build a logging version, copy its files into `rl-cc-train/` in place of the
originals and build again.

## Train

From `agent/`, one seed shown:

```bash
python train.py --variant proposed --seed 0 --delta 2.5 --n-var 20
python train.py --variant vanilla  --seed 0 --delta 0.0 --n-var 20
python sweep_delta.py                 # reward screening
```

## Evaluate

The scripts in `evaluation/full_length/` produced the reported results. They read from
`~/goodput_check` and `~/thesis-cc`, so change those paths at the top of each script
before running them.

The statistics use the seed as the unit: the ten episodes are averaged within each seed
before the paired comparisons.

## SHAP analysis and perturbation test

From the repository root:

```bash
unzip data/eval/proposed_telemetry.zip -d data/eval
python agent/shap_analysis.py
python evaluation/perturbation_test.py
python evaluation/extra_checks.py
```

## Known issues

- **Queue size:** the configured queue is installed on the access links, not at the
  bottleneck, which uses the ns-3 default. The two queue-size scenarios are therefore
  the same condition and are counted once.
- **Logged throughput:** `agent/evaluate.py` counts every acknowledged segment, including
  duplicate ACKs, while CUBIC and BBR were logged as in-order data at the receiver. The
  paper instead reports in-order goodput for all protocols.
- **Monitoring interval:** an interval closes once one congestion window is acknowledged
  or after 1 s. During loss recovery this can be a single ACK, much shorter than one RTT.
  Training episodes are limited to 400 intervals; the reported evaluation runs for the
  full simulated duration.
- **Variance window:** the penalty's window counts intervals, not time, so most windows are
  shorter than one RTT.
- **Window update:** the action is applied at each new cumulative ACK, so it can compound
  within an interval. It is not applied during fast recovery.
- **Loss and RTT:** the agent's loss count includes only retransmission timeouts, and its
  RTT sample is rarely updated during loss recovery. The paper reports packet drops and
  packet-measured RTT.

The training code is kept as it was used, including these issues.

## License

GPL-2.0, the license of ns-3 and the ns3-gym code this work builds on. See `LICENSE`.
