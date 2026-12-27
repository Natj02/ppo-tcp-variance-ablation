# PPO-based TCP congestion control with a throughput-variance penalty

Code, trained models, and data for a study that tests whether a throughput-variance
penalty makes a PPO congestion controller more stable. Two agents, identical except
for the penalty, are compared with each other and with TCP CUBIC and TCP BBR in ns-3.
The models were first trained for the first author's master's thesis.

## Contents

| Folder | What it holds |
|---|---|
| `simulator/` | ns-3 simulation, the C++ TCP agent, and the version that logs goodput and packet RTT |
| `agent/` | Gym environment, training, evaluation, reward screening, and SHAP analysis |
| `evaluation/` | Full-length evaluation, statistics, figures, and the perturbation test |
| `models/` | Final models: `delta2.5_N20_seed*` (with penalty) and `delta0_N20_seed*` (without) |
| `data/` | Reward screening runs and the evaluation telemetry used for SHAP |
| `results/`, `figures/` | Tables and figures reported in the paper |

## Requirements

ns-3.40 with the ns3-gym (opengym) module, and the Python packages in `env-lock.txt`.

## Build

Copy the files in `simulator/` to `contrib/opengym/examples/rl-cc-train/` inside ns-3.40,
then:

```bash
cd <ns-3.40>
./ns3 build
export NS3_DIR=$(pwd)
```

## Run

From `agent/`, one seed shown:

```bash
python train.py --variant proposed --seed 0 --delta 2.5 --n-var 20
python train.py --variant vanilla  --seed 0 --delta 0.0 --n-var 20
python sweep_delta.py                 # reward screening
```

SHAP analysis and perturbation test, from the repository root:

```bash
unzip data/eval/proposed_telemetry.zip -d data/eval
python agent/shap_analysis.py
python evaluation/perturbation_test.py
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
- **Loss and RTT:** the agent's loss count includes only retransmission timeouts, and its
  RTT sample is rarely updated during loss recovery. The paper reports packet drops and
  packet-measured RTT.

The training code is kept as it was used, including these issues.

## License

GPL-2.0, the license of ns-3 and the ns3-gym code this work builds on. See `LICENSE`.

## Reported evaluation

- `simulator/goodput_logging/`: simulator used for Table III and Fig. 2
- `simulator/window_logging/`: same simulator with congestion window logging (Fig. 3)
- `simulator/opengym_examples_CMakeLists.txt`: replaces `contrib/opengym/examples/CMakeLists.txt`
- `evaluation/full_length/`: scripts for the full-length runs, statistics, and figures
- `results/first_400_intervals/`: comparison over the agent's first 400 intervals

To build either logging version, copy its files into `rl-cc-train/` in place of the originals and run `./ns3 build`.
