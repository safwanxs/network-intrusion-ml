"""Synthetic NSL-KDD-style network flow dataset generator and CSV validator."""

from pathlib import Path
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "count",
    "srv_count",
    "serror_rate",
    "same_srv_rate",
]

CLASSES = ["normal", "dos_burst", "probe_scan"]


def generate_flow_data(n_samples: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic defensive network flow telemetry across normal, dos_burst, and probe_scan."""
    if n_samples < 60:
        raise ValueError("n_samples must be at least 60.")

    rng = np.random.default_rng(seed)
    labels = rng.choice(CLASSES, size=n_samples, p=[0.55, 0.25, 0.20])

    rows = []
    for lbl in labels:
        if lbl == "normal":
            duration = int(rng.exponential(15))
            proto = rng.choice(["tcp", "udp", "icmp"], p=[0.75, 0.20, 0.05])
            service = rng.choice(["http", "https", "dns", "ssh"], p=[0.45, 0.30, 0.15, 0.10])
            flag = rng.choice(["SF", "S0"], p=[0.92, 0.08])
            src_bytes = int(rng.integers(120, 4500))
            dst_bytes = int(rng.integers(200, 12000))
            count = int(rng.integers(1, 25))
            srv_count = int(rng.integers(1, 20))
            serror_rate = round(float(rng.uniform(0.0, 0.08)), 3)
            same_srv_rate = round(float(rng.uniform(0.75, 1.0)), 3)
        elif lbl == "dos_burst":
            duration = int(rng.integers(0, 3))
            proto = rng.choice(["tcp", "icmp"], p=[0.70, 0.30])
            service = rng.choice(["http", "private", "ecr_i"])
            flag = rng.choice(["S0", "REJ", "SF"], p=[0.65, 0.25, 0.10])
            src_bytes = int(rng.integers(0, 800))
            dst_bytes = int(rng.integers(0, 150))
            count = int(rng.integers(80, 500))
            srv_count = int(rng.integers(60, 450))
            serror_rate = round(float(rng.uniform(0.55, 1.0)), 3)
            same_srv_rate = round(float(rng.uniform(0.70, 1.0)), 3)
        else:  # probe_scan
            duration = int(rng.integers(0, 5))
            proto = rng.choice(["tcp", "udp"])
            service = rng.choice(["other", "private", "http", "ssh"])
            flag = rng.choice(["REJ", "RSTR", "S0"], p=[0.45, 0.35, 0.20])
            src_bytes = int(rng.integers(0, 300))
            dst_bytes = int(rng.integers(0, 100))
            count = int(rng.integers(25, 180))
            srv_count = int(rng.integers(1, 10))
            serror_rate = round(float(rng.uniform(0.10, 0.50)), 3)
            same_srv_rate = round(float(rng.uniform(0.02, 0.25)), 3)

        rows.append(
            {
                "duration": duration,
                "protocol_type": proto,
                "service": service,
                "flag": flag,
                "src_bytes": src_bytes,
                "dst_bytes": dst_bytes,
                "count": count,
                "srv_count": srv_count,
                "serror_rate": serror_rate,
                "same_srv_rate": same_srv_rate,
                "label": lbl,
            }
        )

    return pd.DataFrame(rows)


def load_flow_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate a network flow CSV."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    df = pd.read_csv(p)
    missing = [c for c in FEATURE_COLUMNS + ["label"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df
