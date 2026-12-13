"""
Calibrate Sentence-BERT similarity into a duplicate probability with isotonic regression.

Output
    calibrated_pairs.csv   every pair with probability column: p_isotonic_cv
    printed                ECE and Brier score on the cross-fitted probabilities

Usage
  python calibrate.py pairs_music.csv records_music.csv
"""

import sys
import numpy as np
import pandas as pd
from Isotonic_calibration_class import IsotonicCalibration

# In add_labels, we add a label column to the pairs DataFrame based on whether the two records belong to the same group in the records DataFrame.
def add_labels(pairs, records):
    group_of = records.set_index("record_id")["group_id"]
    pairs = pairs.copy()
    pairs["group_a"] = pairs["rec_a"].map(group_of)
    pairs["group_b"] = pairs["rec_b"].map(group_of)
    pairs["label"] = (pairs["group_a"] == pairs["group_b"]).astype(int)
    return pairs

# In ece, we calculate the Expected Calibration Error (ECE) of the predicted probabilities p with respect to the true labels y. 
# Here for easier understanding: https://towardsdatascience.com/expected-calibration-error-ece-a-step-by-step-visual-explanation-with-python-code-c3e9aa12937d/

def ece(y, p, n_bins=10):
    y, p = np.asarray(y), np.asarray(p)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for k in range(n_bins):
        m = bins == k
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return total

# In brier, we calculate the Brier score of the predicted probabilities p with respect to the true labels y.

def brier(y, p):
    return np.mean((p - y) ** 2)

# In fit_isotonic, we calculated the isotonic regression model

def fit_isotonic(train):
    return IsotonicCalibration().fit(train["similarity"].values, train["label"].values)

# In cross_fit, we perform cross-validation to fit the isotonic regression model on different folds of 
# the data and obtain calibrated probabilities for each pair.
# For seed we used 42 because: The Hitchhiker's Guide to the Galaxy :)
def cross_fit(pairs, records, folds=5, seed=42):
    rng = np.random.default_rng(seed)
    groups = records["group_id"].unique()
    fold_of_group = dict(zip(groups, rng.permutation(len(groups)) % folds))
    fold_a = pairs["group_a"].map(fold_of_group).values
    fold_b = pairs["group_b"].map(fold_of_group).values
    p_iso = np.full(len(pairs), np.nan)
    for fold in range(folds):
        iso = fit_isotonic(pairs[(fold_a != fold) & (fold_b != fold)])
        target = fold_a == fold
        p_iso[target] = iso.predict(pairs.loc[target, "similarity"].values)
    return p_iso

# In main, we read the input pairs and calibrated
def main(pairs_path, records_path):
    pairs = pd.read_csv(pairs_path)
    records = pd.read_csv(records_path)
    pairs = add_labels(pairs, records)
    pairs["p_isotonic_cv"] = cross_fit(pairs, records)
    y = pairs["label"].values
    p_raw = np.clip(pairs["similarity"].values, 0, 1)
    p_iso = pairs["p_isotonic_cv"].values
    print(f"pairs: {len(pairs)} ({y.sum()} duplicates)")
    print("\nmethod      ECE     Brier")
    for name, p in [("raw cosine", p_raw), ("isotonic", p_iso)]:
        print(f"{name:<10} {ece(y, p):.4f}  {brier(y, p):.4f}")
    pairs.drop(columns=["group_a", "group_b"]).to_csv("calibrated_pairs.csv", index=False)
    print("\nsaved: calibrated_pairs.csv (probability column: p_isotonic_cv)")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
