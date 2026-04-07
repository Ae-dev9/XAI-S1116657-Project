# XAI S1116657 Project: Decision Tree vs DICE Counterfactuals for Loan Approval

## Project Overview

This project compares two Explainable AI (XAI) methods for understanding loan rejection decisions:
1. Decision Tree: interpretable model providing global feature importances and local decision paths
2. Diverse Counterfactual Explanations (DICE): A post-hoc method generating actionable counterfactuals for rejected applicants

## Project Structure

```
├── README.md                    ← Project documentation
├── requirements.txt             ← Python dependencies
├── loan_data.csv                ← Dataset (45,000 loan applications)
├── 01_data_exploration.py       ← EDA: distributions, class balance, correlations
├── 02_decision_tree.py          ← Decision Tree model + feature importances + local explanations
├── 03_counterfactuals_dice.py   ← DiCE counterfactual generation for rejected applicants
└── 04_comparison.py             ← Comparison of both XAI methods + evaluation metrics
```

## Dataset

- **Source**: Loan Approval Classification Dataset (Ta-wei Lo, Kaggle)
- **Size**: 45,000 records, 14 features
- **Target**: `loan_status` (1 = approved, 0 = rejected)

## Installation

1. Clone this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the files in order, due the fact that each builds on the previous:

```bash
python 01_data_exploration.py       # Understand + EDA on the data
python 02_decision_tree.py          # Train model, generates explanations
python 03_counterfactuals_dice.py   # Generate counterfactual explanations
python 04_comparison.py             # Compare both XAI methods
```

## Output Files

The scripts generate intermediate files used by the next scripts:
- `dt_model.pkl` – The trained Decision Tree model
- `encoders.pkl` – The label encoders for categorical features
- `processed_data.pkl` – Train/test splits and feature names
- `dice_change_freq.pkl` – DiCE feature change frequency analysis

## Author

Abdulaziz Elayah, S1116657

