"""Train Decision Tree baseline vs Random Forest for defensive intrusion detection."""

import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data import FEATURE_COLUMNS, generate_flow_data, load_flow_csv

NUM_COLS = ["duration", "src_bytes", "dst_bytes", "count", "srv_count", "serror_rate", "same_srv_rate"]
CAT_COLS = ["protocol_type", "service", "flag"]


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )


def train_and_evaluate(
    df: pd.DataFrame | None = None,
    artifacts_dir: str | Path = "artifacts",
    seed: int = 42,
) -> dict:
    """Train shallow Decision Tree baseline vs Random Forest."""
    if df is None:
        df = generate_flow_data(n_samples=2400, seed=seed)

    X = df[FEATURE_COLUMNS]
    y = df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    dt_pipe = Pipeline([("prep", _preprocessor()), ("clf", DecisionTreeClassifier(max_depth=3, random_state=seed))])
    rf_pipe = Pipeline(
        [("prep", _preprocessor()), ("clf", RandomForestClassifier(n_estimators=120, max_depth=10, random_state=seed))]
    )

    dt_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    dt_pred = dt_pipe.predict(X_test)
    rf_pred = rf_pipe.predict(X_test)

    out = Path(artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_pipe, out / "intrusion_model.joblib")

    report = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "models": {
            "decision_tree_baseline": {
                "accuracy": round(float(accuracy_score(y_test, dt_pred)), 4),
                "macro_f1": round(float(f1_score(y_test, dt_pred, average="macro")), 4),
            },
            "random_forest": {
                "accuracy": round(float(accuracy_score(y_test, rf_pred)), 4),
                "macro_f1": round(float(f1_score(y_test, rf_pred, average="macro")), 4),
            },
        },
        "random_forest_per_class": classification_report(y_test, rf_pred, output_dict=True),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def predict_flow(flow: dict, model_path: str | Path = "artifacts/intrusion_model.joblib") -> dict:
    """Classify a single network flow record."""
    missing = [c for c in FEATURE_COLUMNS if c not in flow]
    if missing:
        raise ValueError(f"Missing flow fields: {missing}")
    p = Path(model_path)
    if not p.exists():
        train_and_evaluate(artifacts_dir=p.parent)
    model = joblib.load(p)
    row = pd.DataFrame([{c: flow[c] for c in FEATURE_COLUMNS}])
    pred = str(model.predict(row)[0])
    probs = model.predict_proba(row)[0]
    classes = list(model.classes_)
    return {
        "predicted_class": pred,
        "confidence": round(float(max(probs)), 4),
        "probabilities": {c: round(float(pr), 4) for c, pr in zip(classes, probs)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Defensive Network Intrusion ML CLI")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    args = parser.parse_args()
    df = load_flow_csv(args.csv) if args.csv else generate_flow_data()
    print(json.dumps(train_and_evaluate(df=df, artifacts_dir=args.artifacts_dir), indent=2))


if __name__ == "__main__":
    main()
