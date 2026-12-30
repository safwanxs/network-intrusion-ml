"""Tests for Defensive Network Intrusion ML."""

import pytest

from src.data import FEATURE_COLUMNS, generate_flow_data, load_flow_csv
from src.train import predict_flow, train_and_evaluate


def test_generate_flow_data_and_missing_csv(tmp_path):
    df = generate_flow_data(n_samples=150, seed=7)
    assert len(df) == 150
    for col in FEATURE_COLUMNS + ["label"]:
        assert col in df.columns

    with pytest.raises(FileNotFoundError):
        load_flow_csv(tmp_path / "missing.csv")


def test_train_and_predict_flow(tmp_path):
    report = train_and_evaluate(artifacts_dir=tmp_path, seed=42)
    rf_f1 = report["models"]["random_forest"]["macro_f1"]
    dt_f1 = report["models"]["decision_tree_baseline"]["macro_f1"]
    assert rf_f1 >= dt_f1
    assert rf_f1 >= 0.90

    res = predict_flow(
        {
            "duration": 0,
            "protocol_type": "tcp",
            "service": "private",
            "flag": "S0",
            "src_bytes": 120,
            "dst_bytes": 0,
            "count": 250,
            "srv_count": 220,
            "serror_rate": 0.92,
            "same_srv_rate": 0.95,
        },
        model_path=tmp_path / "intrusion_model.joblib",
    )
    assert res["predicted_class"] in {"normal", "dos_burst", "probe_scan"}


def test_predict_flow_missing_field_raises():
    with pytest.raises(ValueError):
        predict_flow({"duration": 1})
