"""
Tạo sample nhỏ từ creditcard.csv gốc để đẩy lên GitHub / chạy CI.

Cách làm: random 950 normal + 50 fraud (~5% fraud, giả lập imbalance mà vẫn nhỏ).
Bản cũ chỉ có 5 fraud: sau khi split theo thời gian, validation/test có thể không còn
fraud nào -> không tính được PR-AUC. 50 fraud đủ để cả 3 tập đều có fraud.
"""

import os

import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
_LOCAL_DATA = os.path.join(BASE_DIR, "data", "raw", "creditcard.csv")
_ROOT_DATA = os.path.join(REPO_ROOT, "data", "raw", "creditcard.csv")
DATA_PATH = _LOCAL_DATA if os.path.exists(_LOCAL_DATA) else _ROOT_DATA
SAMPLE_PATH = os.path.join(BASE_DIR, "data", "raw", "creditcard_sample.csv")
N_NORMAL = 950
N_FRAUD = 50
SEED = 42


def main():
    df = pd.read_csv(DATA_PATH)  # bản cũ gọi FULL_PATH chưa định nghĩa -> NameError

    normal_sample = df[df["Class"] == 0].sample(n=N_NORMAL, random_state=SEED)
    fraud_sample = df[df["Class"] == 1].sample(n=N_FRAUD, random_state=SEED)

    sample = (
        pd.concat([normal_sample, fraud_sample])
        .sort_values("Time")
        .reset_index(drop=True)
    )
    os.makedirs(os.path.dirname(SAMPLE_PATH), exist_ok=True)
    sample.to_csv(SAMPLE_PATH, index=False)

    print(f"Saved {len(sample)} rows to {SAMPLE_PATH} (normal={N_NORMAL}, fraud={N_FRAUD})")
    print(sample["Class"].value_counts())


if __name__ == "__main__":
    main()
