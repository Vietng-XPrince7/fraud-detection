"""
Tạo sample nhỏ từ creditcard.csv gốc để đẩy lên GitHub.

Cách làm: random 95 normal + 5 fraud (giữ nguyên tỷ lệ ~5% fraud
để sample giả lập imbalance mà vẫn đủ nhỏ, nhanh để CI/CD chạy).
"""

import pandas as pd

DATA_PATH = "data/raw/creditcard.csv"
SAMPLE_PATH = "data/raw/creditcard_sample.csv"
N_NORMAL = 95
N_FRAUD = 5
SEED = 42

def main():
    df = pd.read_csv(FULL_PATH)

    normal_sample = df[df["Class"] == 0].sample(n=N_NORMAL, random_state=SEED)
    fraud_sample = df[df["Class"] == 1].sample(n=N_FRAUD, random_state=SEED)

    sample = (
        pd.concat([normal_sample, fraud_sample])
        .sort_values("Time")
        .reset_index(drop=True)
    )
    sample.to_csv(SAMPLE_PATH, index=False)

    print(f"Saved {len(sample)} rows to {SAMPLE_PATH} (normal={N_NORMAL}, fraud={N_FRAUD})")
    print(sample["Class"].value_counts())

if __name__ == "__main__":
    main()