import joblib
import numpy as np
import pandas as pd
from bio_platform.models.train import MODEL_PATH

def predict_df(df: pd.DataFrame) -> pd.DataFrame:
    bundle = joblib.load(MODEL_PATH)
    pipe = bundle["pipeline"]
    feats = bundle["features"]

    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise ValueError(
            f"Uploaded CSV is missing required feature columns: {missing}. "
            f"Expected: {feats}"
        )

    X = df[feats].apply(pd.to_numeric, errors="coerce")
    medians = bundle.get("medians")
    if medians:
        X = X.fillna(pd.Series(medians))
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)

    out = df.copy()
    probs = pipe.predict_proba(X)
    out["pred_prob"] = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
    out["pred_label"] = (out["pred_prob"] >= 0.5).astype(int)
    return out
