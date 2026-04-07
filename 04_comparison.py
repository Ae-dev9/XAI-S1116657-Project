import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import spearmanr
 
with open("dt_model.pkl", "rb") as f:
    dt_model = pickle.load(f)
 
with open("processed_data.pkl", "rb") as f:
    X_train, X_test, y_train, y_test, feature_names = pickle.load(f)
 
try:
    with open("dice_change_freq.pkl", "rb") as f:
        dice_change_freq = pickle.load(f)
    dice_available = True
    print("DICE results loaded.")
except FileNotFoundError:
    print("Error: dice_change_freq.pkl not found. You need to run 03_counterfactuals_dice.py first.")
    dice_available = False
 
#Decision Tree feature importances
dt_importances = dt_model.feature_importances_
sorted_idx = np.argsort(dt_importances)[::-1]
dt_sorted_features = [feature_names[i] for i in sorted_idx]
dt_sorted_importances = dt_importances[sorted_idx]
 
print("\nTop Decision Tree features by importance:")
for feat, imp in zip(dt_sorted_features[:8], dt_sorted_importances[:8]):
    print(f"  {feat:<35} {imp:.4f}")
 
#Comparison of DT importances vs DICE change frequencies
if dice_available:
    shared_features = [f for f in dt_sorted_features if f in dice_change_freq]
    dt_vals   = [dt_importances[feature_names.index(f)] for f in shared_features]
    dice_vals = [dice_change_freq.get(f, 0) for f in shared_features]
 
    #Normalises to 0–1 so both scales can be compared on the same plot
    dt_norm   = np.array(dt_vals) / (max(dt_vals) + 1e-9)
    dice_norm = np.array(dice_vals) / (max(dice_vals) + 1e-9)
 
    x = np.arange(len(shared_features))
    width = 0.4
 
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width/2, dt_norm,   width, label="Decision Tree Importance (normalised)", color="steelblue", alpha=0.85)
    ax.bar(x + width/2, dice_norm, width, label="DICE Change Frequency (normalised)",    color="darkorange", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(shared_features, rotation=45, ha="right")
    ax.set_ylabel("Normalised Score (0 = least, 1 = most important)")
    ax.set_title("Decision Tree vs DICE Feature Importance Comparison")
    ax.legend()
    plt.tight_layout()
    plt.show()
 
    #Spearman rank correlation
    correlation, pvalue = spearmanr(dt_vals, dice_vals)
    print(f"\nSpearman rank correlation: {correlation:.3f}  (p = {pvalue:.4f})")
    if abs(correlation) > 0.6:
        print("Strong agreement: both methods highlight similar features.")
    elif abs(correlation) > 0.3:
        print("Moderate agreement: some overlap, but also differences.")
    else:
        print("Weak agreement: the methods emphasise different features.")
 
    dt_top3   = set(dt_sorted_features[:3])
    dice_top3 = set(sorted(dice_change_freq, key=dice_change_freq.get, reverse=True)[:3])
    overlap   = dt_top3 & dice_top3
    print(f"\nTop 3 by Decision Tree:  {dt_top3}")
    print(f"Top 3 by DICE frequency: {dice_top3}")
    print(f"Overlap: {overlap if overlap else 'None'}")
 
#Test for statbility for the decision tree, same input always gives the same output ---> it's deterministic
print("\nStability check (same input, two runs):")
sample = X_test.iloc[[0]]
pred1 = dt_model.predict_proba(sample)[0]
pred2 = dt_model.predict_proba(sample)[0]
print(f"  Run 1: {pred1}")
print(f"  Run 2: {pred2}")
print(f"  Identical: {np.allclose(pred1, pred2)}")
 
# Quality check,to see if  removing the most important feature affects accuracy
full_acc    = accuracy_score(y_test, dt_model.predict(X_test))
top_feature = dt_sorted_features[0]
print(f"\Quality check, removing top feature: '{top_feature}'")
 
X_train_reduced = X_train.drop(columns=[top_feature])
X_test_reduced  = X_test.drop(columns=[top_feature])
 
dt_reduced = DecisionTreeClassifier(max_depth=5, random_state=42, min_samples_leaf=50)
dt_reduced.fit(X_train_reduced, y_train)
reduced_acc = accuracy_score(y_test, dt_reduced.predict(X_test_reduced))
 
print(f"Accuracy WITH    '{top_feature}': {full_acc:.4f}")
print(f"Accuracy WITHOUT '{top_feature}': {reduced_acc:.4f}")
print(f"Drop: {full_acc - reduced_acc:.4f}")
 
plt.figure(figsize=(7, 5))
bars = plt.bar(
    [f"Full DT\n(all features)", f"DT without\n'{top_feature}'"],
    [full_acc, reduced_acc],
    color=["steelblue", "salmon"]
)
plt.ylabel("Accuracy")
plt.title("Quality Check, the affect of removing the Top Feature")
plt.ylim(0.5, 1.0)
for bar, val in zip(bars, [full_acc, reduced_acc]):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f"{val:.4f}", ha="center", va="bottom", fontweight="bold")
plt.tight_layout()
plt.show()