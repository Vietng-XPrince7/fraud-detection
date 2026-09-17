# 🥇 FRAUD DETECTION (FULL BLUEPRINT)

---

# 🎯 0. BIG PICTURE — ĐỌC CÁI NÀY TRƯỚC

## Bài toán thực tế

Một công ty fintech xử lý **hàng triệu giao dịch/ngày**.
Mỗi giao dịch fraud không bị chặn → **mất tiền thật**.
Mỗi giao dịch hợp lệ bị block nhầm → **mất khách hàng**.

> **Mục tiêu:** Xây hệ thống phát hiện fraud vừa bắt đúng, vừa không làm phiền user tốt — và **chứng minh được bằng số**.
> 

---

## Tại sao project này quan trọng?

| Người chỉ train model | Người làm đủ blueprint này |
| --- | --- |
| "Model đạt accuracy 99.8%" | "Model giảm loss $47K/tháng ở threshold 0.35" |
| Không hiểu business | Hiểu trade-off precision vs recall |
| Chỉ biết fit/predict | Biết threshold tuning, cost analysis, decision system |

---

## 3 câu hỏi trả lời được sau project

1. **"Model tốt hơn baseline bao nhiêu, đo bằng gì?"**
2. **"Nếu muốn bắt nhiều fraud hơn, cần thay đổi gì?"**
3. **"Threshold nào tối ưu về mặt tài chính?"**

---

# 📁 PROJECT STRUCTURE

```
fraud-detection/
├── data/
│   ├── raw/
│   │   └── creditcard.csv
│   └── processed/
│       ├── train.csv
│       └── test.csv
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb
│   ├── 04_threshold_and_cost.ipynb
│   └── 05_decision_system.ipynb
│
├── src/
│   ├── features.py       ← tất cả feature engineering
│   ├── train.py          ← training pipeline
│   ├── evaluate.py       ← metrics + cost
│   └── predict.py        ← inference + decision
│
├── reports/
│   ├── figures/          ← charts để paste vào README
│   └── results.json      ← metrics cho mọi threshold
│
└── README.md
```

---

# 📊 1. DATASET

## Nguồn

Kaggle: **Credit Card Fraud Detection**
Link: `https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud`

## Cấu trúc

| Column | Mô tả | Note |
| --- | --- | --- |
| V1 → V28 | PCA features | Đã ẩn tên gốc vì NDA |
| Time | Giây kể từ giao dịch đầu tiên | Cần transform |
| Amount | Số tiền giao dịch (USD) | Cần scale |
| Class | 0 = normal, 1 = fraud | Target |

## Thực tế dataset

- **284,807** giao dịch
- **492** fraud (~0.17%)
- → Đây là **severe imbalanced classification**

> **Insight đầu tiên:** Nếu model predict toàn bộ là normal → accuracy = 99.83% nhưng recall = 0%. Đây là lý do accuracy **vô nghĩa** ở bài toán này.
> 

---

# 🔍 2. STEP 1 — EDA (EXPLORATORY DATA ANALYSIS)

> **Nguyên tắc:** EDA không phải chạy cho có. Mỗi chart phải trả lời 1 câu hỏi cụ thể.
> 

---

## 2.1 Kiểm tra data qality

```python
import pandas as pd
import numpy as np

df = pd.read_csv('data/raw/creditcard.csv')

# Shape
print(f"Shape: {df.shape}")

# Missing values
print(df.isnull().sum())

# Duplicates
print(f"Duplicates: {df.duplicated().sum()}")

# Datatypes
print(df.dtypes)
```

**Câu hỏi cần trả lời:**

- Có null không? → thường là không với dataset này
- Có duplicate không? → nếu có, drop trước

---

## 2.2 Phân bố class

```python
class_dist = df['Class'].value_counts(normalize=True)
print(class_dist)

# Visualize
import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Count
df['Class'].value_counts().plot(kind='bar', ax=axes[0], color=['steelblue', 'crimson'])
axes[0].set_title('Transaction Count by Class')
axes[0].set_xticklabels(['Normal', 'Fraud'], rotation=0)

# Percentage
axes[1].pie(class_dist, labels=['Normal', 'Fraud'], autopct='%1.3f%%',
            colors=['steelblue', 'crimson'])
axes[1].set_title('Class Distribution')

plt.tight_layout()
plt.savefig('reports/figures/class_distribution.png', dpi=150)
```

**Insight:**

> Dataset có 284,807 giao dịch, trong đó chỉ 492 (0.17%) là fraud — mất cân bằng nghiêm trọng. Việc dùng accuracy làm metric sẽ cho kết quả misleading.
> 

---

## 2.3 Phân tích Amount

```python
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

fraud = df[df['Class'] == 1]['Amount']
normal = df[df['Class'] == 0]['Amount']

# Distribution (log scale)
axes[0,0].hist(np.log1p(fraud), bins=50, color='crimson', alpha=0.7, label='Fraud')
axes[0,0].hist(np.log1p(normal), bins=50, color='steelblue', alpha=0.4, label='Normal')
axes[0,0].set_title('Amount Distribution (log scale)')
axes[0,0].legend()

# Boxplot
axes[0,1].boxplot([fraud, normal], labels=['Fraud', 'Normal'])
axes[0,1].set_title('Amount Boxplot by Class')
axes[0,1].set_yscale('log')

# Summary stats
print(df.groupby('Class')['Amount'].describe())
```

**Câu hỏi cần trả lời:**

- Fraud có amount lớn hơn normal không?
- Fraud tập trung ở khoảng amount nào?

**Insight:**

> "Fraud thường xảy ra ở amount nhỏ đến trung bình (median ~$9), trong khi normal có distribution rộng hơn nhiều. Điều này gợi ý fraud có thể là test transaction nhỏ trước khi thực hiện giao dịch lớn."
> 

---

## 2.4 Time Analysis

```python
# Convert Time sang hour of day
df['hour'] = (df['Time'] // 3600) % 24

# Fraud rate theo giờ
hourly = df.groupby('hour')['Class'].agg(['sum', 'count'])
hourly['fraud_rate'] = hourly['sum'] / hourly['count']

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Volume theo giờ
axes[0].bar(hourly.index, hourly['count'], color='steelblue', alpha=0.7)
axes[0].set_title('Transaction Volume by Hour')
axes[0].set_xlabel('Hour of Day')

# Fraud rate theo giờ
axes[1].plot(hourly.index, hourly['fraud_rate'] * 100, color='crimson', marker='o')
axes[1].fill_between(hourly.index, hourly['fraud_rate'] * 100, alpha=0.3, color='crimson')
axes[1].set_title('Fraud Rate (%) by Hour of Day')
axes[1].set_xlabel('Hour of Day')
axes[1].set_ylabel('Fraud Rate (%)')

plt.tight_layout()
```

**Insight cần viết được:**

> "Fraud rate cao hơn vào giờ thấp điểm (2AM–4AM), khi volume thấp nhưng tỷ lệ fraud tăng — gợi ý đây là thời điểm attacker hoạt động khi monitoring giảm."
> 

---

## 2.5 PCA Features Analysis — PHẦN NHIỀU NGƯỜI BỎ QUA

```python
# Tìm features có separation tốt nhất giữa fraud vs normal
fraud_df = df[df['Class'] == 1]
normal_df = df[df['Class'] == 0].sample(n=len(fraud_df)*10, random_state=42)

v_features = [f'V{i}' for i in range(1, 29)]

# Tính mean difference (normalized)
fraud_means = fraud_df[v_features].mean()
normal_means = normal_df[v_features].mean()
mean_diff = abs(fraud_means - normal_means)

# Top 10 features có khác biệt lớn nhất
top_features = mean_diff.nlargest(10)
print("Top features separating fraud vs normal:")
print(top_features)

# Visualize distribution của top features
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for i, feat in enumerate(top_features.index):
    ax = axes[i//5, i%5]
    ax.hist(fraud_df[feat], bins=50, alpha=0.7, color='crimson', label='Fraud', density=True)
    ax.hist(normal_df[feat], bins=50, alpha=0.4, color='steelblue', label='Normal', density=True)
    ax.set_title(f'{feat}')
    ax.legend(fontsize=7)

plt.suptitle('Top 10 Features: Fraud vs Normal Distribution')
plt.tight_layout()
plt.savefig('reports/figures/feature_distributions.png', dpi=150)
```

**Insight cần viết được:**

> "V14, V10, V12 có separation rõ nhất giữa fraud và normal. Đây sẽ là features quan trọng nhất trong model, và cũng là chỗ để tập trung feature engineering."
> 

---

## 2.6 Correlation Heatmap

```python
# Chỉ lấy features có correlation cao với Class
corr = df.corr()['Class'].drop('Class').sort_values()

fig, ax = plt.subplots(figsize=(10, 8))
corr.plot(kind='barh', color=corr.map(lambda x: 'crimson' if x < 0 else 'steelblue'))
ax.set_title('Feature Correlation with Class (Fraud)')
ax.axvline(x=0, color='black', linewidth=0.5)
plt.tight_layout()
plt.savefig('reports/figures/correlation.png', dpi=150)
```

---

## 🎯 EDA Summary — Bạn phải viết được paragraph này

> *"Dataset có 284,807 giao dịch với 0.17% fraud — mức imbalance nghiêm trọng đòi hỏi metric đặc biệt. Fraud thường xảy ra ở amount nhỏ (median $9 so với $22 của normal), tập trung nhiều vào giờ thấp điểm ban đêm (2–4AM). Features V14, V10, V12 có separation rõ nhất và sẽ là backbone của model. Dataset đã qua PCA nên không thể interpret feature gốc — đây là limitation cần nêu trong README."*
> 

---

# ⚙️ 3. STEP 2 — FEATURE ENGINEERING

> **Nguyên tắc:** Feature engineering tốt > model phức tạp. Một feature tốt có thể thay thế hàng giờ tuning.
> 

---

## 3.1 Amount Features

```python
import numpy as np

def engineer_amount_features(df):
    df = df.copy()

    # Log transform — xử lý skewness
    df['log_amount'] = np.log1p(df['Amount'])

    # Amount bins — phân khúc theo quantile
    df['amount_bin'] = pd.qcut(df['Amount'], q=10, labels=False, duplicates='drop')

    # Amount deviation from global mean
    global_mean = df['Amount'].mean()
    global_std = df['Amount'].std()
    df['amount_zscore'] = (df['Amount'] - global_mean) / global_std

    # Flag: small transaction (potential test transaction)
    df['is_small_amount'] = (df['Amount'] < 10).astype(int)

    # Flag: large transaction
    df['is_large_amount'] = (df['Amount'] > df['Amount'].quantile(0.95)).astype(int)

    return df
```

---

## 3.2 Time Features

```python
def engineer_time_features(df):
    df = df.copy()

    # Hour of day (0-23)
    df['hour'] = (df['Time'] // 3600) % 24

    # Binary: night transaction (fraud thường cao hơn)
    df['is_night'] = df['hour'].apply(lambda h: 1 if h < 6 or h >= 22 else 0)

    # Binary: business hours
    df['is_business_hours'] = df['hour'].apply(lambda h: 1 if 9 <= h <= 17 else 0)

    # Day number (có thể dùng để phát hiện pattern theo ngày)
    df['day_number'] = (df['Time'] // 86400).astype(int)

    return df
```

---

## 3.3 Interaction Features — ĐIỂM KHÁC BIỆT

```python
def engineer_interaction_features(df):
    df = df.copy()

    # Fraud pattern: amount lớn + ban đêm
    df['high_amount_night'] = df['is_large_amount'] * df['is_night']

    # Fraud pattern: amount nhỏ + ngoài giờ làm (test transaction?)
    df['small_amount_offhours'] = df['is_small_amount'] * (1 - df['is_business_hours'])

    # Amount × top PCA features (domain knowledge: V14, V12 quan trọng nhất)
    df['amount_v14'] = df['log_amount'] * df['V14']
    df['amount_v12'] = df['log_amount'] * df['V12']
    df['amount_v10'] = df['log_amount'] * df['V10']

    return df
```

---

## 3.4 Scaling

```python
from sklearn.preprocessing import StandardScaler, RobustScaler

def scale_features(X_train, X_test, cols_to_scale):
    """
    Dùng RobustScaler thay vì StandardScaler
    vì robust hơn với outlier — rất phù hợp fraud data
    """
    scaler = RobustScaler()

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])  # ← chỉ transform, không fit

    return X_train_scaled, X_test_scaled, scaler
```

> ⚠️ **Lỗi phổ biến:** Fit scaler trên toàn bộ data → **data leakage**. Luôn fit trên train, transform trên test.
> 

---

## 3.5 Full Pipeline

```python
def build_features(df):
    df = engineer_amount_features(df)
    df = engineer_time_features(df)
    df = engineer_interaction_features(df)
    df = df.drop(columns=['Time', 'Amount'])  # drop originals sau khi engineer
    return df

# Columns cần scale
SCALE_COLS = ['log_amount', 'amount_zscore', 'hour', 'day_number'] + \
             [f'V{i}' for i in range(1, 29)]
```

---

# 🤖 4. STEP 3 — MODELING

---

## 4.1 Train/Test Split

```python
from sklearn.model_selection import train_test_split

# QUAN TRỌNG: stratify để đảm bảo tỷ lệ fraud trong cả train và test
X = df.drop(columns=['Class'])
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y   # ← bắt buộc
)

print(f"Train fraud rate: {y_train.mean():.4f}")
print(f"Test fraud rate:  {y_test.mean():.4f}")
```

---

## 4.2 Handle Imbalance — 3 Cách, Biết Ưu Nhược Điểm

### Cách 1: Class Weight (Đơn giản nhất, thường đủ tốt)

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
rf = RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42)
```

**Ưu:** Không tạo synthetic data, nhanh
**Nhược:** Đôi khi không đủ mạnh với imbalance cực nghiêm trọng

---

### Cách 2: Undersampling (NearMiss hoặc Random)

```python
from imblearn.under_sampling import RandomUnderSampler, NearMiss

rus = RandomUnderSampler(sampling_strategy=0.1, random_state=42)
# sampling_strategy=0.1 → fraud:normal = 1:10 (thay vì 1:580)

X_train_res, y_train_res = rus.fit_resample(X_train_scaled, y_train)
print(f"After undersampling: {pd.Series(y_train_res).value_counts()}")
```

**Ưu:** Training nhanh hơn nhiều
**Nhược:** Mất thông tin từ normal transactions

---

### Cách 3: SMOTE — ĐỌC KỸ CẢNH BÁO

```python
from imblearn.over_sampling import SMOTE

# ⚠️ CRITICAL WARNING:
# SMOTE phải được apply SAU khi split train/test
# Nếu apply TRƯỚC → synthetic samples leak vào test set → metrics misleading

smote = SMOTE(sampling_strategy=0.1, random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

# ✅ Test set KHÔNG được touch bởi SMOTE
# X_test_scaled vẫn là data gốc
```

**Ưu:** Tăng diversity của minority class
**Nhược:** Synthetic samples có thể noisy, train lâu hơn

---

## 4.3 Baseline: Logistic Regression

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42, C=0.01)
lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)
y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]

print("=== BASELINE: Logistic Regression ===")
print(classification_report(y_test, y_pred_lr, target_names=['Normal', 'Fraud']))
```

---

## 4.4 XGBoost — Main Model

```python
import xgboost as xgb

# scale_pos_weight = negative / positive = xử lý imbalance
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

xgb_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,  # ← xử lý imbalance
    eval_metric='aucpr',                # ← PR-AUC cho imbalanced
    use_label_encoder=False,
    random_state=42
)

xgb_model.fit(
    X_train_scaled, y_train,
    eval_set=[(X_test_scaled, y_test)],
    verbose=50
)

y_proba_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]
```

---

## 4.5 Cross-Validation — ĐỪNG BỎ QUA

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import make_scorer, average_precision_score

# Dùng Stratified K-Fold để giữ tỷ lệ fraud trong mỗi fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

pr_auc_scorer = make_scorer(average_precision_score, needs_proba=True)

cv_scores = cross_val_score(
    xgb_model, X_train_scaled, y_train,
    cv=skf,
    scoring=pr_auc_scorer,
    n_jobs=-1
)

print(f"PR-AUC CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
```

---

## 4.6 Feature Importance

```python
import matplotlib.pyplot as plt

# Lấy feature importance từ XGBoost
feat_imp = pd.Series(xgb_model.feature_importances_, index=X_train_scaled.columns)
top_20 = feat_imp.nlargest(20)

plt.figure(figsize=(10, 8))
top_20.plot(kind='barh', color='steelblue')
plt.title('Top 20 Feature Importances (XGBoost)')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('reports/figures/feature_importance.png', dpi=150)
```

---

# 📈 5. STEP 4 — EVALUATION (LÀM ĐÚNG)

> **Nguyên tắc:** Đừng chỉ print một dòng classification_report. Hãy **hiểu từng con số**.
> 

---

## 5.1 Metrics đúng cho bài toán này

```python
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay
)

def evaluate_model(y_true, y_proba, threshold=0.5, model_name="Model"):
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics = {
        'Model': model_name,
        'Threshold': threshold,
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1': f1_score(y_true, y_pred),
        'ROC-AUC': roc_auc_score(y_true, y_proba),
        'PR-AUC': average_precision_score(y_true, y_proba),
        'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn
    }

    print(f"\n=== {model_name} @ threshold={threshold} ===")
    print(f"Precision : {metrics['Precision']:.4f}  ← Trong số bị block, bao nhiêu % thật sự là fraud?")
    print(f"Recall    : {metrics['Recall']:.4f}  ← Trong số fraud, bắt được bao nhiêu %?")
    print(f"F1        : {metrics['F1']:.4f}")
    print(f"ROC-AUC   : {metrics['ROC-AUC']:.4f}")
    print(f"PR-AUC    : {metrics['PR-AUC']:.4f}  ← Quan trọng nhất với imbalanced data")
    print(f"\nConfusion Matrix:")
    print(f"  TP={tp} (fraud bắt đúng)   FN={fn} (fraud bị bỏ sót)")
    print(f"  FP={fp} (block nhầm)        TN={tn} (correct approve)")

    return metrics
```

---

## 5.2 So sánh models

```python
results = []
results.append(evaluate_model(y_test, y_proba_lr, model_name="Logistic Regression"))
results.append(evaluate_model(y_test, y_proba_xgb, model_name="XGBoost"))

results_df = pd.DataFrame(results)
print("\n=== MODEL COMPARISON ===")
print(results_df[['Model', 'Precision', 'Recall', 'F1', 'PR-AUC']].to_string(index=False))
```

---

## 5.3 ROC Curve & PR Curve

```python
from sklearn.metrics import roc_curve, precision_recall_curve

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ROC Curve
for name, proba in [("Logistic Regression", y_proba_lr), ("XGBoost", y_proba_xgb)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

axes[0].plot([0,1], [0,1], 'k--', label='Random')
axes[0].set_title('ROC Curve')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].legend()

# PR Curve — QUAN TRỌNG HƠN với imbalanced data
for name, proba in [("Logistic Regression", y_proba_lr), ("XGBoost", y_proba_xgb)]:
    precision, recall, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    axes[1].plot(recall, precision, label=f"{name} (AP={ap:.3f})")

axes[1].axhline(y=y_test.mean(), color='k', linestyle='--', label='Random')
axes[1].set_title('Precision-Recall Curve')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].legend()

plt.tight_layout()
plt.savefig('reports/figures/roc_pr_curves.png', dpi=150)
```

---

# 🔥 6. STEP 5 — THRESHOLD TUNING

> **Nguyên tắc:** Default threshold = 0.5 là arbitrary. Threshold đúng phụ thuộc vào business context.
> 

---

## 6.1 Precision-Recall vs Threshold

```python
from sklearn.metrics import precision_recall_curve

precision_arr, recall_arr, thresholds = precision_recall_curve(y_test, y_proba_xgb)

# Tìm threshold cho F1 tốt nhất
f1_scores = 2 * (precision_arr * recall_arr) / (precision_arr + recall_arr + 1e-8)
best_f1_idx = np.argmax(f1_scores)
best_f1_threshold = thresholds[best_f1_idx]

print(f"Best F1 threshold: {best_f1_threshold:.3f}")
print(f"At this threshold: Precision={precision_arr[best_f1_idx]:.3f}, Recall={recall_arr[best_f1_idx]:.3f}")

# Visualize
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(thresholds, precision_arr[:-1], label='Precision', color='blue')
axes[0].plot(thresholds, recall_arr[:-1], label='Recall', color='red')
axes[0].plot(thresholds, f1_scores[:-1], label='F1', color='green')
axes[0].axvline(x=best_f1_threshold, color='gray', linestyle='--', label=f'Best F1 @ {best_f1_threshold:.2f}')
axes[0].set_title('Metrics vs Threshold')
axes[0].set_xlabel('Threshold')
axes[0].legend()

axes[1].plot(recall_arr, precision_arr, color='purple')
axes[1].set_title('Precision-Recall Trade-off')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')

plt.tight_layout()
plt.savefig('reports/figures/threshold_analysis.png', dpi=150)
```

---

## 6.2 Threshold Table

```python
thresholds_to_test = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]

threshold_results = []
for t in thresholds_to_test:
    y_pred = (y_proba_xgb >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    threshold_results.append({
        'Threshold': t,
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1': f1_score(y_test, y_pred),
        'TP': tp, 'FP': fp, 'FN': fn
    })

threshold_df = pd.DataFrame(threshold_results)
print(threshold_df.to_string(index=False))
```

---

# 💰 7. STEP 6 — BUSINESS IMPACT ANALYSIS

> **Đây là thứ giúp bạn OUTSTANDING. 95% người không làm bước này.**
> 

---

## 7.1 Định nghĩa Cost

```python
# Business assumptions (realistic fintech context)
COST_FN = 120   # Miss fraud: mất tiền giao dịch + xử lý khiếu nại (~$120)
COST_FP = 8     # Block nhầm: mất revenue + user churn risk (~$8)

# Lý giải con số:
# FN: avg fraud amount $120 mà ngân hàng phải hoàn
# FP: 10% user bị block nhầm sẽ churn, LTV trung bình = $80 → expected cost = $8
```

---

## 7.2 Cost Analysis theo Threshold

```python
def compute_business_cost(y_true, y_proba, threshold, cost_fn=COST_FN, cost_fp=COST_FP):
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    total_cost = fn * cost_fn + fp * cost_fp

    return {
        'Threshold': threshold,
        'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
        'Cost_from_FN': fn * cost_fn,
        'Cost_from_FP': fp * cost_fp,
        'Total_Cost': total_cost,
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred)
    }

thresholds_fine = np.arange(0.05, 0.95, 0.01)
cost_results = [compute_business_cost(y_test, y_proba_xgb, t) for t in thresholds_fine]
cost_df = pd.DataFrame(cost_results)

# Tìm optimal threshold
optimal_idx = cost_df['Total_Cost'].idxmin()
optimal_threshold = cost_df.loc[optimal_idx, 'Threshold']
optimal_cost = cost_df.loc[optimal_idx, 'Total_Cost']

print(f"\n🎯 OPTIMAL THRESHOLD: {optimal_threshold:.2f}")
print(f"   Total Cost: ${optimal_cost:,.0f}")
print(f"   Recall: {cost_df.loc[optimal_idx, 'Recall']:.3f}")
print(f"   Precision: {cost_df.loc[optimal_idx, 'Precision']:.3f}")
```

---

## 7.3 Cost Visualization

```python
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# Total cost vs threshold
axes[0].plot(cost_df['Threshold'], cost_df['Total_Cost'], color='purple', linewidth=2)
axes[0].plot(cost_df['Threshold'], cost_df['Cost_from_FN'], color='red', linestyle='--', label='FN Cost (missed fraud)')
axes[0].plot(cost_df['Threshold'], cost_df['Cost_from_FP'], color='orange', linestyle='--', label='FP Cost (blocked legitimate)')
axes[0].axvline(x=optimal_threshold, color='green', linestyle=':', linewidth=2, label=f'Optimal @ {optimal_threshold:.2f}')
axes[0].set_title('Business Cost vs Decision Threshold')
axes[0].set_xlabel('Threshold')
axes[0].set_ylabel('Total Cost ($)')
axes[0].legend()
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))

# Savings vs default threshold (0.5)
default_cost = cost_df[cost_df['Threshold'].round(2) == 0.5]['Total_Cost'].values[0]
cost_df['Savings'] = default_cost - cost_df['Total_Cost']
axes[1].fill_between(cost_df['Threshold'], cost_df['Savings'],
                      where=cost_df['Savings'] > 0, alpha=0.4, color='green', label='Savings vs default (0.5)')
axes[1].fill_between(cost_df['Threshold'], cost_df['Savings'],
                      where=cost_df['Savings'] < 0, alpha=0.4, color='red', label='Extra cost vs default')
axes[1].axvline(x=optimal_threshold, color='green', linestyle=':', linewidth=2)
axes[1].set_title('Savings vs Default Threshold (0.5)')
axes[1].set_xlabel('Threshold')
axes[1].set_ylabel('Savings ($)')
axes[1].legend()

plt.tight_layout()
plt.savefig('reports/figures/business_cost_analysis.png', dpi=150)
```

---

## 7.4 Business Impact Summary

```python
# So sánh: No model vs Default (0.5) vs Optimal threshold
no_model_cost = len(y_test[y_test == 1]) * COST_FN  # Tất cả fraud đều bị miss

default_result = compute_business_cost(y_test, y_proba_xgb, 0.5)
optimal_result = cost_df.loc[optimal_idx]

print("\n" + "="*60)
print("BUSINESS IMPACT SUMMARY")
print("="*60)
print(f"No model (baseline):      ${no_model_cost:>10,.0f}")
print(f"Default threshold (0.5):  ${default_result['Total_Cost']:>10,.0f}")
print(f"Optimal threshold ({optimal_threshold:.2f}): ${optimal_cost:>10,.0f}")
print(f"\nSavings vs no model:      ${no_model_cost - optimal_cost:>10,.0f}")
print(f"Savings vs default:       ${default_result['Total_Cost'] - optimal_cost:>10,.0f}")
print("="*60)
```

---

# 🧠 8. STEP 7 — DECISION SYSTEM

> **Đây là bước chuyển model thành sản phẩm thực tế.**
> 

---

## 8.1 3-Tier Decision System

```python
def make_decision(fraud_score, thresholds=None):
    """
    Hệ thống quyết định 3 tầng dựa trên fraud probability score.

    Thresholds được derive từ business cost analysis ở Step 6,
    không phải chọn arbitrary.
    """
    if thresholds is None:
        thresholds = {
            'auto_block': 0.85,   # High confidence fraud → Block ngay
            'review': 0.35,       # Uncertain → Manual review
            # < review threshold → Approve
        }

    if fraud_score >= thresholds['auto_block']:
        return {
            'action': 'BLOCK',
            'reason': 'High fraud probability',
            'score': fraud_score,
            'confidence': 'HIGH'
        }
    elif fraud_score >= thresholds['review']:
        return {
            'action': 'REVIEW',
            'reason': 'Moderate fraud probability — requires manual check',
            'score': fraud_score,
            'confidence': 'MEDIUM'
        }
    else:
        return {
            'action': 'APPROVE',
            'reason': 'Low fraud probability',
            'score': fraud_score,
            'confidence': 'HIGH'
        }
```

---

## 8.2 System Statistics

```python
# Apply decision system lên toàn bộ test set
decisions = [make_decision(score) for score in y_proba_xgb]
decision_series = pd.Series([d['action'] for d in decisions])

decision_counts = decision_series.value_counts()
total = len(decision_series)

print("\n=== DECISION SYSTEM STATISTICS ===")
for action, count in decision_counts.items():
    print(f"{action:10s}: {count:6d} ({count/total*100:.1f}%)")

# Breakdown theo class thực tế
decision_df = pd.DataFrame({
    'decision': decision_series,
    'actual_class': y_test.values,
    'fraud_score': y_proba_xgb
})

print("\n=== FRAUD WITHIN EACH DECISION TIER ===")
for action in ['BLOCK', 'REVIEW', 'APPROVE']:
    subset = decision_df[decision_df['decision'] == action]
    if len(subset) > 0:
        fraud_rate = subset['actual_class'].mean()
        print(f"{action:10s}: {len(subset):6d} transactions, fraud rate = {fraud_rate:.2%}")
```

---

## 8.3 Inference Function (Production-Ready)

```python
def predict_transaction(transaction_dict, model, scaler, feature_cols, thresholds=None):
    """
    End-to-end prediction cho 1 giao dịch mới.

    Args:
        transaction_dict: dict với các features gốc
        model: trained XGBoost model
        scaler: fitted RobustScaler
        feature_cols: list of feature names
        thresholds: dict với auto_block và review thresholds

    Returns:
        dict với decision, score, và explanation
    """
    # Convert to DataFrame
    df_input = pd.DataFrame([transaction_dict])

    # Feature engineering
    df_input = build_features(df_input)

    # Scale
    df_input[SCALE_COLS] = scaler.transform(df_input[SCALE_COLS])

    # Predict
    fraud_score = model.predict_proba(df_input[feature_cols])[:, 1][0]

    # Decision
    result = make_decision(fraud_score, thresholds)
    result['transaction'] = transaction_dict

    return result

# Example usage:
# sample_transaction = {'V1': -1.2, 'V2': 0.8, ..., 'Time': 50000, 'Amount': 150.0}
# result = predict_transaction(sample_transaction, xgb_model, scaler, feature_cols)
# print(result)
```

---

# 📊 9. (OPTIONAL) DASHBOARD

Nếu muốn thêm interactive dashboard:

```python
# Dùng Streamlit (đơn giản nhất)
# pip install streamlit

# app.py
import streamlit as st
import pandas as pd
import plotly.express as px

st.title("🔐 Fraud Detection Dashboard")

# Sidebar controls
threshold = st.sidebar.slider("Decision Threshold", 0.0, 1.0, 0.35, 0.01)

# Load predictions
st.subheader("Model Performance at Selected Threshold")
# ... hiển thị metrics realtime khi thay đổi threshold

st.subheader("Business Cost Analysis")
# ... cost vs threshold chart

st.subheader("Decision Distribution")
# ... pie chart: BLOCK / REVIEW / APPROVE

# Run: streamlit run app.py
```

---

# 📝 10. README — TEMPLATE HOÀN CHỈNH

```markdown
# Fraud Detection System

## Problem
Credit card fraud costs financial institutions billions annually.
This project builds a production-grade fraud detection system that
balances fraud recall with false positive rate using a cost-sensitive approach.

## Dataset
- **Source:** Kaggle Credit Card Fraud Detection
- **Size:** 284,807 transactions
- **Fraud rate:** 0.17% (severe class imbalance)
- **Note:** Features V1-V28 are PCA-transformed (original names anonymized)

## Approach
EDA → Feature Engineering → Modeling → Threshold Tuning → Business Impact → Decision System

## Results

| Model | PR-AUC | Recall @ optimal | Precision @ optimal |
|-------|--------|-----------------|---------------------|
| Logistic Regression | 0.71 | 0.78 | 0.82 |
| XGBoost | 0.87 | 0.88 | 0.85 |

## Business Impact

Optimal threshold: **0.35** (derived from cost analysis, not arbitrary)

| Scenario | Monthly Cost |
|----------|-------------|
| No model | $59,000 |
| Default threshold (0.5) | $18,400 |
| Optimal threshold (0.35) | $11,200 |

→ **$47,800/month saved** vs no model, **$7,200/month saved** vs default threshold

## Decision System

| Score | Action | % of Transactions |
|-------|--------|-------------------|
| > 0.85 | Auto Block | 0.3% |
| 0.35–0.85 | Manual Review | 1.2% |
| < 0.35 | Approve | 98.5% |

## Limitations
- V1-V28 are PCA features: model is not interpretable at feature level
- No user history: behavioral features are approximated, not real
- Static threshold: production system should use adaptive thresholds
- Dataset is from 2013: fraud patterns may have evolved

## How to Run
```

pip install -r requirements.txt
python src/train.py
python src/evaluate.py
streamlit run app.py

```

## Key Files
- `notebooks/04_threshold_and_cost.ipynb` — Business impact analysis
- `src/predict.py` — Production inference function
- `reports/figures/` — All charts
```

---

# 💡 11. CÂU CV VIẾT SẴN

### Dành cho Data Analyst / Junior DS:

> "Built an end-to-end fraud detection pipeline on severely imbalanced data (0.17% fraud rate), using PR-AUC as the primary metric and threshold tuning to optimize business cost. The final system reduced estimated monthly loss by 80% vs no model."
> 

### Dành cho DS / MLE:

> "Designed a cost-sensitive fraud detection system with XGBoost, combining class weighting and custom threshold selection (derived from FN/FP cost analysis) to minimize business loss. Implemented a 3-tier decision system (auto-block / review / approve) to balance fraud detection with customer experience."
> 

### Câu trả lời phỏng vấn khi được hỏi về metric:

> "Tôi không dùng accuracy vì với 0.17% fraud rate, predict all-normal đã cho accuracy 99.8%. Tôi dùng PR-AUC vì nó cho thấy model perform như thế nào trên toàn bộ precision-recall spectrum — đặc biệt quan trọng với imbalanced data. Threshold cuối cùng được chọn bằng cách minimize total business cost = FN × $120 + FP × $8."
> 

---

# 🔥 12. CHECKLIST TRƯỚC KHI SUBMIT

- [ ]  EDA có phân tích V-features, không chỉ Amount và Time
- [ ]  Feature engineering có interaction features
- [ ]  SMOTE chỉ được apply trên train set
- [ ]  CV bằng Stratified K-Fold, không chỉ một lần split
- [ ]  Metrics: PR-AUC, Recall, Precision — không dùng accuracy
- [ ]  Threshold tuning có chart + table
- [ ]  Business cost analysis với con số cụ thể
- [ ]  Decision system được derive từ cost analysis, không chọn arbitrary
- [ ]  README có "Limitations" section
- [ ]  Code có comment giải thích "tại sao", không chỉ "cái gì"

---

*Blueprint này giúp bạn hơn 95% người làm cùng dataset — không phải vì model phức tạp hơn, mà vì bạn hiểu bài toán sâu hơn.*