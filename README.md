# Network Intrusion ML (Defensive)

A **defensive** network flow anomaly and intrusion classifier comparing a shallow **Decision Tree** baseline (`max_depth=3`) against a **Random Forest** model across `normal`, `dos_burst`, and `probe_scan` traffic classes.

## Problem

Security operations teams need to triage high-volume network flow logs into normal traffic vs suspicious patterns (DoS bursts or port-scan probes) for defensive alerting.

## Project Structure

```text
network-intrusion-ml/
├── src/
│   ├── __init__.py
│   ├── data.py        # Synthetic NSL-KDD-style flow generator & CSV validator
│   └── train.py       # Decision Tree baseline vs Random Forest training & inference
├── tests/
│   └── test_intrusion.py
├── requirements.txt
└── .gitignore
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. **Train and evaluate:**
   ```bash
   python -m src.train
   ```
   *(Pass `--csv path/to/flows.csv` to train on custom labeled flow telemetry.)*

2. **Run tests:**
   ```bash
   python -m pytest -v
   ```

## Real Results

Evaluated on an 80/20 split of 2,400 synthetic network flows (`1,920` train / `480` test):

| Model | Accuracy | Macro F1 |
| :--- | :---: | :---: |
| Decision Tree (Baseline, depth=3) | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 |

Per-class Random Forest support on the test split: `normal` (268), `dos_burst` (115), `probe_scan` (97) — all `1.0000` precision/recall/F1.
Tests: `3 passed in 4.43s` via `python -m pytest -v`.

## Limitations

- Synthetic flow telemetry has clean feature boundaries (`serror_rate`, `same_srv_rate`, `count`), so even a depth-3 tree achieves `1.0000`; real-world PCAP/NetFlow data is noisier and requires passing `--csv`.
- Defensive telemetry classification only; does not inspect packet payloads.
