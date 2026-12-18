import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from bio_platform.config import ARTIFACTS
from bio_platform.pipelines.ingest import load_datasets
from bio_platform.pipelines.preprocess import clean_biomedical_df

MODEL_PATH = ARTIFACTS / "model.joblib"
METRICS_PATH = ARTIFACTS / "metrics.json"

def train():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    df = load_datasets()
    X, y, _ = clean_biomedical_df(df)
    if y is None or y.nunique() < 2:
        raise ValueError("Dataset must contain at least 2 target classes to train.")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=150, random_state=42)),
    ])
    pipe.fit(X_tr, y_tr)

    probs = pipe.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc = float(roc_auc_score(y_te, probs))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")

    rf = pipe.named_steps["clf"]
    importances = dict(sorted(
        zip(X.columns, [float(v) for v in rf.feature_importances_]),
        key=lambda kv: kv[1],
        reverse=True,
    ))

    metrics = {
        "roc_auc_holdout": auc,
        "roc_auc_cv_mean": float(np.mean(cv_auc)),
        "roc_auc_cv_std": float(np.std(cv_auc)),
        "accuracy": float(accuracy_score(y_te, preds)),
        "f1": float(f1_score(y_te, preds, zero_division=0)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "features": list(X.columns),
        "feature_importances": importances,
    }

    medians = {c: float(X[c].median()) for c in X.columns}
    joblib.dump(
        {"pipeline": pipe, "features": list(X.columns), "medians": medians, "auc": auc},
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {MODEL_PATH} | Holdout AUC: {auc:.3f} | 5-fold CV AUC: {metrics['roc_auc_cv_mean']:.3f}")

if __name__ == "__main__":
    train()
