"""
Data loading - tách riêng khỏi train.py để:
1. train.py, evaluate.py, notebook gọi chung 1 nguồn, không lặp code.
2. Dễ mock/test: unit test có thể gọi load_data(use_sample=True) 
"""

import os
import pandas as pd

RAW_DIR = "data/raw"
FULL_DATA_PATH = os.path.join(RAW_DIR, "creditcard.csv")
SAMPLE_DATA_PATH = os.path.join(RAW_DIR, "creditcard_sample.csv")

def load_data(use_sample: bool = False) -> pd.DataFrame:
    """
    Load data from CSV file.

    Args:
        use_sample (bool): If True, load the sample dataset; otherwise, load the full dataset.
    """
    path = SAMPLE_DATA_PATH if use_sample else FULL_DATA_PATH
    df = pd.read_csv(path)
    n_dup = df.duplicated().sum()
    if n_dup > 0:
        print(f"[data] Dropping {n_dup} duplicate rows from {path}")
        df = df.drop_duplicates()
    return df