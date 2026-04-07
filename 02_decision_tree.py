import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

file_path = Path(__file__).parent / "loan_data.csv"
df = pd.read_csv(file_path)
df = df[df["person_age"] <= 100].copy()

X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# Label encode categorical columns, because need numeric data for decision tree sklearn
categorical_cols = [
    "person_gender", "person_education", "person_home_ownership",
    "loan_intent", "previous_loan_defaults_on_file"
]
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le
    print(f"Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)
print(f"\nTraining samples: {len(X_train)}, Test samples: {len(X_test)}")

# max depth = 5 and min amples leaf = 50 ---> keeps the tree readable and reduces overfitting
dt_model = DecisionTreeClassifier(max_depth=5, random_state=42, min_samples_leaf=50)
dt_model.fit(X_train, y_train)

y_pred = dt_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Rejected", "Approved"]))

#Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Rejected", "Approved"],
            yticklabels=["Rejected", "Approved"])
plt.title("Confusion Matrix – Decision Tree")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.show()

#Global feature importances, gini reduction for each feature
feature_names = X.columns.tolist()
importances = dt_model.feature_importances_
sorted_idx = np.argsort(importances)[::-1]
sorted_features = [feature_names[i] for i in sorted_idx]
sorted_importances = importances[sorted_idx]

plt.figure(figsize=(10, 6))
bars = plt.bar(sorted_features, sorted_importances, color="steelblue")
plt.xlabel("Feature")
plt.ylabel("Importance (Gini reduction)")
plt.title("Decision Tree – Global Feature Importances")
plt.xticks(rotation=45, ha="right")
for bar, val in zip(bars, sorted_importances):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
             f"{val:.3f}", ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.show()

print("\nFeature importances (sorted):")
for feat, imp in zip(sorted_features, sorted_importances):
    print(f"  {feat:<35} {imp:.4f}")

#Tree structure only top 3 levels,makes it more readble
plt.figure(figsize=(20, 8))
plot_tree(
    dt_model,
    feature_names=feature_names,
    class_names=["Rejected", "Approved"],
    filled=True,
    max_depth=3,
    fontsize=9,
    impurity=True,
    rounded=True
)
plt.title("Decision Tree Structure (Top 3 Levels)\nBlue = Approved, Orange = Rejected", fontsize=13)
plt.tight_layout()
plt.show()

#Local explanation, traces the decision path for one rejected applicant
rejected_mask = y_test == 0
rejected_indices = X_test[rejected_mask].index
example_idx = rejected_indices[0]
example = X_test.loc[[example_idx]]

print("\nLocal explanation — rejected applicant:")
print(example.T)

node_indicator = dt_model.decision_path(example)
leaf_id = dt_model.apply(example)
feature_idx = dt_model.tree_.feature
thresholds = dt_model.tree_.threshold
node_ids = node_indicator.indices[node_indicator.indptr[0]: node_indicator.indptr[1]]

print("\nDecision path:")
for node_id in node_ids:
    if feature_idx[node_id] < 0:
        print(f"  Leaf: Predict = {'Approved' if dt_model.tree_.value[node_id].argmax() else 'Rejected'}")
    else:
        feat_name = feature_names[feature_idx[node_id]]
        threshold = thresholds[node_id]
        sample_val = example.iloc[0, feature_idx[node_id]]
        direction = "<=" if sample_val <= threshold else ">"
        print(f"  Node {node_id}: {feat_name} = {sample_val:.2f}  {direction}  {threshold:.2f}")

pred = dt_model.predict(example)[0]
prob = dt_model.predict_proba(example)[0]
print(f"\nFinal prediction: {'Approved' if pred == 1 else 'Rejected'}")
print(f"Approval probability: {prob[1]:.2%}")

#Saves model and data for use in scripts 03 and 04
with open("dt_model.pkl", "wb") as f:
    pickle.dump(dt_model, f)
with open("encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)
with open("processed_data.pkl", "wb") as f:
    pickle.dump((X_train, X_test, y_train, y_test, feature_names), f)

print("\nSaved: dt_model.pkl, encoders.pkl, processed_data.pkl")