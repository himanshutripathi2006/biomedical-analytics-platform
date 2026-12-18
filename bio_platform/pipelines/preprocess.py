import pandas as pd
from bio_platform.config import ID_COL, TARGET_COL

def clean_biomedical_df(df: pd.DataFrame):
    df = df.drop_duplicates(subset=[ID_COL]).copy()
    feature_cols = [
        c for c in df.select_dtypes(include="number").columns if c != TARGET_COL
    ]
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    X = df[feature_cols]
    y = df[TARGET_COL].astype(int) if TARGET_COL in df.columns else None
    meta = df[[c for c in [ID_COL, "source"] if c in df.columns]]
    return X, y, meta
