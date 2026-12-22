"""
Data loading + chronological split - nguồn duy nhất cho train.py, evaluate.py, notebook.

Lý do tách riêng:
1. train.py / evaluate.py / notebook gọi chung 1 nguồn, không lặp code
   (trước đây train.py tự định nghĩa lại load_data -> 2 bản dễ lệch nhau).
2. Split nằm ở đây để train.py và evaluate.py CHẮC CHẮN chia giống hệt nhau.
3. Dễ test: load_data(use_sample=True), time_split(df) có thể gọi trực tiếp.
"""

import os

import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
_LOCAL_FULL_DATA = os.path.join(RAW_DIR, "creditcard.csv")
_ROOT_FULL_DATA = os.path.join(REPO_ROOT, "data", "raw", "creditcard.csv")
FULL_DATA_PATH = _LOCAL_FULL_DATA if os.path.exists(_LOCAL_FULL_DATA) else _ROOT_FULL_DATA
SAMPLE_DATA_PATH = os.path.join(RAW_DIR, "creditcard_sample.csv")


def load_data(use_sample: bool = False) -> pd.DataFrame:
    """
    Load data from CSV, drop duplicate rows, sort theo Time.

    Args:
        use_sample (bool): True -> dùng file sample nhỏ; False -> dataset đầy đủ.
    """
    path = SAMPLE_DATA_PATH if use_sample else FULL_DATA_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"[data] Không tìm thấy file dữ liệu tại: {path}")

    df = pd.read_csv(path)
    n_dup = int(df.duplicated().sum())
    if n_dup > 0:
        print(f"[data] Dropping {n_dup} duplicate rows from {path}")
        df = df.drop_duplicates()

    # Sort ổn định theo Time để split theo thời gian luôn tái lập được.
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def time_split(df: pd.DataFrame, val_frac: float = 0.2, test_frac: float = 0.2):
    """
    Chia THEO THỜI GIAN: train (cũ nhất) | validation | test (mới nhất).

    Vì sao không dùng random split: production là dự đoán tương lai, và random split
    cho phép model "nhìn thấy" giao dịch xảy ra SAU giao dịch cần dự đoán
    -> số liệu lạc quan. Validation dùng để early-stopping + chọn threshold;
    test chỉ dùng 1 lần để báo cáo cuối.
    """
    if not 0 < val_frac + test_frac < 1:
        raise ValueError("val_frac + test_frac phải nằm trong (0, 1)")

    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    n_train = n - n_val - n_test

    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_train + n_val]
    test = df.iloc[n_train + n_val:]
    return train, val, test


def split_xy(df: pd.DataFrame):
    """Tách features thô (Time, Amount, V1..V28) và nhãn Class."""
    return df.drop(columns=["Class"]), df["Class"]
