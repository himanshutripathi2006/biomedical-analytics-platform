import numpy as np
import pandas as pd
from bio_platform.config import DATA_RAW, ID_COL, TARGET_COL

def load_datasets() -> pd.DataFrame:
    csv_files = list(DATA_RAW.glob("*.csv"))
    if csv_files:
        frames = []
        for i, p in enumerate(csv_files):
            df = pd.read_csv(p)
            df["source"] = p.stem
            if ID_COL not in df.columns:
                df[ID_COL] = [f"{p.stem}_{r}" for r in range(len(df))]
            frames.append(df)
        return pd.concat(frames, ignore_index=True)

    rng = np.random.default_rng(42)
    n = 300
    cohort_a = pd.DataFrame({
        ID_COL: [f"GEO_{i}" for i in range(n // 2)],
        "source": "GEO_demo",
        "biomarker_1": rng.normal(10, 2, n // 2),
        "biomarker_2": rng.normal(5, 1.5, n // 2),
        TARGET_COL: rng.integers(0, 2, n // 2),
    })
    cohort_b = pd.DataFrame({
        ID_COL: [f"UNIPROT_{i}" for i in range(n // 2)],
        "source": "UniProt_demo",
        "biomarker_1": rng.normal(11.2, 2.2, n // 2),
        "biomarker_2": rng.normal(4.8, 1.6, n // 2),
        TARGET_COL: rng.integers(0, 2, n // 2),
    })
    return pd.concat([cohort_a, cohort_b], ignore_index=True)
