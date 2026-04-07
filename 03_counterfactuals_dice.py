import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import dice_ml
import random
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

#Loads the split from file 02 so, the train/test split used stays consistent
with open("processed_data.pkl", "rb") as f:
    X_train, X_test, y_train, y_test, feature_names = pickle.load(f)

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

#Loads the raw not encoded data, because DICE needs the original categorical values
file_path = Path(__file__).parent / "loan_data.csv"
df_original = pd.read_csv(file_path)
df_original = df_original[df_original["person_age"] <= 100].copy()
continuous_features = [
    "person_age", "person_income", "person_emp_exp",
    "loan_amnt", "loan_int_rate", "loan_percent_income",
    "cb_person_cred_hist_length", "credit_score"
]

categorical_features = [
    "person_gender", "person_education", "person_home_ownership",
    "loan_intent", "previous_loan_defaults_on_file"
]

dice_data = dice_ml.Data(
    dataframe=df_original,
    continuous_features=continuous_features,
    outcome_name="loan_status"
)

#Builds pipeline that handles encoding internal, DICE needs this to work with the raw data
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), continuous_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

X_raw = df_original.drop("loan_status", axis=1)
y_raw = df_original["loan_status"]
X_raw_train, X_raw_test, y_raw_train, y_raw_test = train_test_split(
    X_raw, y_raw, test_size=0.30, random_state=42
)

rf_pipeline.fit(X_raw_train, y_raw_train)
pipeline_acc = accuracy_score(y_raw_test, rf_pipeline.predict(X_raw_test))
print(f"RF Pipeline Accuracy (used by DICE): {pipeline_acc:.4f}")

dice_model = dice_ml.Model(model=rf_pipeline, backend="sklearn")

#These are features the applicant can practically change: age, gender, prior defaults ---> immutable
actionable_features = [
    "person_income",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "credit_score",
    "person_emp_exp",
    "loan_intent"
]


explainer = dice_ml.Dice(dice_data, dice_model, method="random")

#It selects here three rejected applicants at different income levels
rejected_test = X_raw_test[y_raw_test == 0]
print(f"\nRejected applicants in test set: {len(rejected_test)}")

rejected_test_sorted = rejected_test.sort_values("person_income")
example_low  = rejected_test_sorted.iloc[[0]]
example_mid  = rejected_test_sorted.iloc[[len(rejected_test_sorted)//2]]
example_high = rejected_test_sorted.iloc[[-1]]

examples = {
    "Low Income Rejected":  example_low,
    "Mid Income Rejected":  example_mid,
    "High Income Rejected": example_high
}

for label, applicant in examples.items():
    print(f"\n{label}")
    print(applicant[["person_income", "loan_amnt", "credit_score",
                      "loan_percent_income", "person_age", "person_education"]].to_string())

    try:
        cf = explainer.generate_counterfactuals(
            applicant,
            total_CFs=3,
            desired_class=1,
            features_to_vary=actionable_features
        )
        cf.visualize_as_dataframe(show_only_changes=True)

        print("\nCounterfactual suggestions (changes needed for approval):")
        cf_df = cf.cf_examples_list[0].final_cfs_df
        print(cf_df[actionable_features + ["loan_status"]].to_string())

    except Exception as e:
        print(f"Could not generate counterfactuals: {e}")

#Feature change frequency, runs DICE over 20 rejected applicants to see which features it modifies the most
print("\nRunning DICE on 20 rejected applicants to track feature change frequency...")
random.seed(42)
np.random.seed(42)
sample_rejected = rejected_test.sample(20, random_state=42)
change_counts = {feat: 0 for feat in actionable_features}
total_cfs = 0

for i in range(len(sample_rejected)):
    applicant = sample_rejected.iloc[[i]]
    try:
        cf = explainer.generate_counterfactuals(
            applicant, total_CFs=3, desired_class=1,
            features_to_vary=actionable_features
        )
        cf_df = cf.cf_examples_list[0].final_cfs_df
        original_vals = applicant[actionable_features].values[0]
        for _, cf_row in cf_df[actionable_features].iterrows():
            total_cfs += 1
            for j, feat in enumerate(actionable_features):
                if str(cf_row[feat]) != str(original_vals[j]):
                    change_counts[feat] += 1
    except Exception:
        pass

if total_cfs > 0:
    change_freq = {k: v / total_cfs for k, v in change_counts.items()}
    features_sorted = sorted(change_freq.keys(), key=lambda x: change_freq[x], reverse=True)
    freqs_sorted = [change_freq[f] for f in features_sorted]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(features_sorted, freqs_sorted, color="darkorange")
    plt.xlabel("Feature")
    plt.ylabel("Proportion of Counterfactuals Where Feature Changed")
    plt.title("DICE – Feature Change Frequency\n(Higher = changed more often to flip rejection to approval)")
    plt.xticks(rotation=45, ha="right")
    for bar, val in zip(bars, freqs_sorted):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.show()

    print("\nDICE Feature Change Frequencies:")
    for feat in features_sorted:
        print(f"  {feat:<35} {change_freq[feat]:.3f}")

    with open("dice_change_freq.pkl", "wb") as f:
        pickle.dump(change_freq, f)

print("\nDICE is complete.")