import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

file_path = Path(__file__).parent / "loan_data.csv"
df = pd.read_csv(file_path)

print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.dtypes)
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

#The description mentions suspicious ages above 100, likely data entry errors so we adjust for these
old_people = df[df["person_age"] > 100]
print(f"\nRecords with age > 100: {len(old_people)} — removing these")
df = df[df["person_age"] <= 100].copy()
print(f"Dataset size after cleanup: {df.shape[0]} rows")

#Checks class balance, to see skew
class_counts = df["loan_status"].value_counts()
labels = ["Rejected (0)", "Approved (1)"]

plt.figure(figsize=(6, 4))
plt.bar(labels, class_counts.values, color=["salmon", "steelblue"])
plt.title("Loan Approval Class Distribution")
plt.ylabel("Number of Applicants")
for i, v in enumerate(class_counts.values):
    plt.text(i, v + 100, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plt.show()

print(f"Approved: {class_counts[1]} ({100*class_counts[1]/len(df):.1f}%)")
print(f"Rejected: {class_counts[0]} ({100*class_counts[0]/len(df):.1f}%)")

#Distributions of numeric features
numeric_features = [
    "person_age", "person_income", "loan_amnt",
    "loan_int_rate", "credit_score", "loan_percent_income"
]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
for i, feature in enumerate(numeric_features):
    axes[i].hist(df[feature], bins=40, color="steelblue", edgecolor="white")
    axes[i].set_title(f"Distribution of {feature}")
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel("Count")
plt.suptitle("Numeric Feature Distributions", fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

#Credit score 
plt.figure(figsize=(8, 5))
sns.boxplot(x="loan_status", y="credit_score", data=df,
            hue="loan_status", palette=["salmon", "steelblue"], legend=False)
plt.xticks([0, 1], ["Rejected", "Approved"])
plt.title("Credit Score by Loan Status")
plt.tight_layout()
plt.show()

#correlation matrix
numeric_df = df[numeric_features + ["loan_status"]]
corr = numeric_df.corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Matrix (Numeric Features)")
plt.tight_layout()
plt.show()

print("\nCorrelations with loan_status:")
print(corr["loan_status"].sort_values(ascending=False))

#Categorical features vs loan outcome
cat_features = ["person_education", "person_home_ownership", "loan_intent",
                "previous_loan_defaults_on_file"]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
for i, feature in enumerate(cat_features):
    grouped = df.groupby([feature, "loan_status"]).size().unstack(fill_value=0)
    grouped.columns = ["Rejected", "Approved"]
    grouped.plot(kind="bar", ax=axes[i], color=["salmon", "steelblue"])
    axes[i].set_title(f"Loan Status by {feature}")
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel("Count")
    axes[i].tick_params(axis="x", rotation=30)
    axes[i].legend()
plt.suptitle("Categorical Features vs Loan Status", fontsize=14, y=1.01)
plt.tight_layout()
plt.show()