# ============================================================
#  LOAN PREDICTION - Full ML Project
#  Tech Stack: Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)

# ── Plotting style ──────────────────────────────────────────
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.dpi': 130, 'font.size': 11})

print("=" * 55)
print("  LOAN PREDICTION PROJECT")
print("=" * 55)


# ────────────────────────────────────────────────────────────
# STEP 1 · Load & Basic Checks
# ────────────────────────────────────────────────────────────
df = pd.read_csv("loan_prediction.csv")

print(f"\n[Step 1] Dataset shape : {df.shape}")
print(f"Columns               : {df.columns.tolist()}")
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nClass distribution:\n{df['Loan_Status'].value_counts()}")
print(f"\nApproval rate: {(df['Loan_Status']=='Y').mean()*100:.1f}%")


# ────────────────────────────────────────────────────────────
# STEP 2 · Data Cleaning
# ────────────────────────────────────────────────────────────
df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0], inplace=True)
df['Credit_History'] = pd.to_numeric(df['Credit_History'], errors='coerce')
df['Credit_History'].fillna(df['Credit_History'].mode()[0], inplace=True)

for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Final check — drop any remaining rows with NaN (safety net)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"\n[Step 2] Missing values after cleaning: {df.isnull().sum().sum()}")
print(f"         Rows after cleaning            : {len(df)}")


# ────────────────────────────────────────────────────────────
# STEP 3 · EDA  –  4-panel figure
# ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Loan Prediction — Exploratory Data Analysis", fontsize=15, fontweight='bold')

# 3a · Credit History vs Loan Status
credit_tab = df.groupby(['Credit_History', 'Loan_Status']).size().unstack(fill_value=0)
credit_tab.plot(kind='bar', ax=axes[0, 0], color=['#E07B7B', '#6BAF92'], edgecolor='white')
axes[0, 0].set_title("Credit History vs Approval")
axes[0, 0].set_xlabel("Credit History  (0 = None, 1 = Good)")
axes[0, 0].set_ylabel("Count")
axes[0, 0].set_xticklabels(['No Credit History', 'Good Credit History'], rotation=0)
axes[0, 0].legend(title='Loan Status')

# 3b · Applicant Income distribution
axes[0, 1].hist(df['ApplicantIncome'], bins=35, color='#5B9BD5', edgecolor='white', alpha=0.85)
axes[0, 1].set_title("Applicant Income Distribution")
axes[0, 1].set_xlabel("Applicant Income")
axes[0, 1].set_ylabel("Frequency")

# 3c · Education vs Loan Status
edu_tab = df.groupby(['Education', 'Loan_Status']).size().unstack(fill_value=0)
edu_tab.plot(kind='bar', ax=axes[1, 0], color=['#E07B7B', '#6BAF92'], edgecolor='white')
axes[1, 0].set_title("Education vs Approval")
axes[1, 0].set_xlabel("")
axes[1, 0].set_ylabel("Count")
axes[1, 0].set_xticklabels(edu_tab.index, rotation=0)
axes[1, 0].legend(title='Loan Status')

# 3d · Loan Amount distribution
axes[1, 1].hist(df['LoanAmount'], bins=35, color='#A78BC8', edgecolor='white', alpha=0.85)
axes[1, 1].set_title("Loan Amount Distribution")
axes[1, 1].set_xlabel("Loan Amount (thousands)")
axes[1, 1].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("eda_charts.png", bbox_inches='tight')
plt.close()
print("\n[Step 3] EDA charts saved → eda_charts.png")


# ────────────────────────────────────────────────────────────
# STEP 4 · Feature Engineering
# ────────────────────────────────────────────────────────────
df['TotalIncome']    = df['ApplicantIncome'] + df['CoapplicantIncome']
df['LoanAmount_log'] = np.log(df['LoanAmount'])
df['TotalIncome_log']= np.log(df['TotalIncome'] + 1)

print(f"\n[Step 4] New features added: TotalIncome, LoanAmount_log, TotalIncome_log")


# ────────────────────────────────────────────────────────────
# STEP 5 · Encode Categorical Variables
# ────────────────────────────────────────────────────────────
df_model = df.drop(columns=['Loan_ID'])       # drop ID before encoding

le = LabelEncoder()
for col in df_model.select_dtypes(include='object').columns:
    df_model[col] = le.fit_transform(df_model[col])

print(f"\n[Step 5] Encoded columns: {df_model.select_dtypes(include='int').columns.tolist()}")


# ────────────────────────────────────────────────────────────
# STEP 6 · Train / Test Split
# ────────────────────────────────────────────────────────────
X = df_model.drop('Loan_Status', axis=1)
y = df_model['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\n[Step 6] Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")


# ────────────────────────────────────────────────────────────
# STEP 7 · Logistic Regression (Baseline)
# ────────────────────────────────────────────────────────────
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

acc_lr = accuracy_score(y_test, y_pred_lr)
print(f"\n[Step 7] Logistic Regression Accuracy: {acc_lr*100:.2f}%")
print("\nClassification Report (Logistic Regression):")
print(classification_report(y_test, y_pred_lr, target_names=['Rejected (N)', 'Approved (Y)']))


# ────────────────────────────────────────────────────────────
# STEP 8 · Random Forest (Improved Model)
# ────────────────────────────────────────────────────────────
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

acc_rf = accuracy_score(y_test, y_pred_rf)
print(f"\n[Step 8] Random Forest Accuracy: {acc_rf*100:.2f}%")
print("\nClassification Report (Random Forest):")
print(classification_report(y_test, y_pred_rf, target_names=['Rejected (N)', 'Approved (Y)']))


# ────────────────────────────────────────────────────────────
# STEP 9 · Results Figure  –  3-panel
# ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Loan Prediction — Model Results", fontsize=14, fontweight='bold')

# 9a · Confusion Matrix – Logistic Regression
ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix(y_test, y_pred_lr),
    display_labels=['Rejected', 'Approved']
).plot(ax=axes[0], colorbar=False, cmap='Blues')
axes[0].set_title(f"Logistic Regression\nAccuracy: {acc_lr*100:.1f}%")

# 9b · Confusion Matrix – Random Forest
ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix(y_test, y_pred_rf),
    display_labels=['Rejected', 'Approved']
).plot(ax=axes[1], colorbar=False, cmap='Greens')
axes[1].set_title(f"Random Forest\nAccuracy: {acc_rf*100:.1f}%")

# 9c · Feature Importances (Random Forest)
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
top10 = feat_imp.tail(10)
axes[2].barh(top10.index, top10.values, color='#5B9BD5', edgecolor='white')
axes[2].set_title("Top 10 Feature Importances\n(Random Forest)")
axes[2].set_xlabel("Importance")

plt.tight_layout()
plt.savefig("model_results.png", bbox_inches='tight')
plt.close()
print("\n[Step 9] Model result charts saved → model_results.png")


# ────────────────────────────────────────────────────────────
# STEP 10 · Summary
# ────────────────────────────────────────────────────────────
top3_features = feat_imp.tail(3).index.tolist()[::-1]

print("\n" + "=" * 55)
print("  PROJECT SUMMARY")
print("=" * 55)
print(f"  Dataset       : 614 applicants, 12 features")
print(f"  Target        : Loan_Status (Y/N)")
print(f"  LR Accuracy   : {acc_lr*100:.1f}%")
print(f"  RF Accuracy   : {acc_rf*100:.1f}%")
print(f"  Top Drivers   : {', '.join(top3_features)}")
print("=" * 55)
print("\n  RESUME BULLET:")
print("  • Built Loan Approval Prediction model (Logistic")
print(f"    Regression + Random Forest); achieved {acc_rf*100:.0f}%")
print(f"    accuracy; identified {top3_features[0]} as top driver")
print("=" * 55)
