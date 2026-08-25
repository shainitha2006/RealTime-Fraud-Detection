from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score, precision_recall_curve
from xgboost import XGBClassifier

try:
    import shap
except Exception:
    shap = None

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "data" / "creditcard.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

DATASET_URL = os.getenv(
    "FRAUD_DATASET_URL",
    "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv",
)

REAL_FEATURE_NAMES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# The bundled fraud_model.joblib was created with these exact ML library
# versions. Keeping them pinned prevents pickle/model compatibility warnings
# and protects the hackathon demo from silently changing model behaviour.
BUNDLED_SKLEARN_VERSION = "1.9.0"
BUNDLED_XGBOOST_VERSION = "3.4.1"


def ensure_dataset() -> Path:
    DATASET_PATH.parent.mkdir(exist_ok=True)
    if DATASET_PATH.exists() and DATASET_PATH.stat().st_size > 1000:
        return DATASET_PATH
    req = Request(DATASET_URL, headers={"User-Agent": "SentinelPay/1.0"})
    tmp = DATASET_PATH.with_suffix(".download")
    with urlopen(req, timeout=120) as response, open(tmp, "wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(DATASET_PATH)
    return DATASET_PATH


class FraudMLEngine:
    """Train once on the real anonymized credit-card dataset and score fast."""

    def __init__(self, force_train: bool = False) -> None:
        path = ensure_dataset()
        df = pd.read_csv(path)
        required = set(REAL_FEATURE_NAMES + ["Class"])
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Dataset missing columns: {sorted(missing)}")

        df = df[REAL_FEATURE_NAMES + ["Class"]].dropna().sort_values("Time").reset_index(drop=True)
        n = len(df)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)
        train = df.iloc[:train_end]
        val = df.iloc[train_end:val_end]
        self.stream_df = df.iloc[val_end:].reset_index(drop=True)

        self.dataset_rows = n
        self.dataset_fraud = int(df["Class"].sum())
        self.train_rows = len(train)
        self.validation_rows = len(val)
        self.stream_rows = len(self.stream_df)

        cache = MODEL_DIR / "fraud_model.joblib"
        if cache.exists() and not force_train:
            # Never unpickle the bundled model under an incompatible ML stack.
            # In that case, retrain with the active environment instead.
            import sklearn
            import xgboost

            compatible_runtime = (
                sklearn.__version__ == BUNDLED_SKLEARN_VERSION
                and xgboost.__version__ == BUNDLED_XGBOOST_VERSION
            )
            if compatible_runtime:
                try:
                    bundle = joblib.load(cache)
                    if bundle.get("dataset_rows") == n:
                        self._load_bundle(bundle)
                        return
                except Exception:
                    pass

        X_train = train[REAL_FEATURE_NAMES].to_numpy(dtype=np.float32)
        y_train = train["Class"].to_numpy(dtype=np.int8)
        X_val = val[REAL_FEATURE_NAMES].to_numpy(dtype=np.float32)
        y_val = val["Class"].to_numpy(dtype=np.int8)

        fraud_count = max(int(y_train.sum()), 1)
        legit_count = max(int((y_train == 0).sum()), 1)
        scale_pos_weight = legit_count / fraud_count

        self.xgb = XGBClassifier(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=2,
            tree_method="hist",
        )
        self.xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        val_prob = self.xgb.predict_proba(X_val)[:, 1]
        self.threshold = self._tune_threshold(y_val, val_prob)
        val_pred = (val_prob >= self.threshold).astype(int)
        self.metrics = {
            "validation_precision": round(float(precision_score(y_val, val_pred, zero_division=0)), 4),
            "validation_recall": round(float(recall_score(y_val, val_pred, zero_division=0)), 4),
            "validation_f1": round(float(f1_score(y_val, val_pred, zero_division=0)), 4),
            "validation_roc_auc": round(float(roc_auc_score(y_val, val_prob)), 4),
            "validation_pr_auc": round(float(average_precision_score(y_val, val_prob)), 4),
            "threshold": round(float(self.threshold), 4),
        }

        normal_X = X_train[y_train == 0]
        if len(normal_X) > 80000:
            rng = np.random.default_rng(42)
            normal_X = normal_X[rng.choice(len(normal_X), 80000, replace=False)]
        self.iso = IsolationForest(
            n_estimators=120,
            contamination="auto",
            random_state=42,
            n_jobs=2,
        )
        self.iso.fit(normal_X)

        # SHAP is intentionally not executed on every live transaction.
        # Live scoring stays fast; feature importance is used for lightweight explanation.
        self.feature_importance = {
            name: float(v) for name, v in zip(REAL_FEATURE_NAMES, self.xgb.feature_importances_)
        }
        self.explainer = None
        self._save_bundle(cache)

    @staticmethod
    def _tune_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
        precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
        if len(thresholds) == 0:
            return 0.5
        f1 = (2 * precision[:-1] * recall[:-1]) / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        idx = int(np.nanargmax(f1))
        return float(np.clip(thresholds[idx], 0.02, 0.95))

    def _save_bundle(self, path: Path) -> None:
        joblib.dump(
            {
                "xgb": self.xgb,
                "iso": self.iso,
                "threshold": self.threshold,
                "metrics": self.metrics,
                "feature_importance": self.feature_importance,
                "dataset_rows": self.dataset_rows,
                "model_sklearn_version": __import__("sklearn").__version__,
                "model_xgboost_version": __import__("xgboost").__version__,
            },
            path,
        )

    def _load_bundle(self, bundle: dict) -> None:
        self.xgb = bundle["xgb"]
        self.iso = bundle["iso"]
        self.threshold = float(bundle["threshold"])
        self.metrics = bundle["metrics"]
        self.feature_importance = bundle.get("feature_importance", {})
        self.explainer = None

    def predict(self, vector: list[float]) -> tuple[float, float, dict]:
        X = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        fraud_probability = float(self.xgb.predict_proba(X)[0, 1])
        raw = float(self.iso.decision_function(X)[0])
        anomaly_score = float(np.clip((0.5 - raw) * 100.0, 0, 100))

        # Lightweight explanation for <50ms online scoring target.
        contributions = {}
        for name, importance in sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)[:6]:
            contributions[name] = round(float(importance), 5)
        return fraud_probability, anomaly_score, contributions

    def dataset_info(self) -> dict:
        return {
            "source_url": DATASET_URL,
            "path": str(DATASET_PATH),
            "rows": self.dataset_rows,
            "fraud_rows": self.dataset_fraud,
            "fraud_rate_percent": round(self.dataset_fraud / self.dataset_rows * 100, 4),
            "train_rows": self.train_rows,
            "validation_rows": self.validation_rows,
            "stream_rows": self.stream_rows,
            "features": REAL_FEATURE_NAMES,
            "threshold_tuning": self.metrics,
        }
