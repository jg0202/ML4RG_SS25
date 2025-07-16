import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
import statsmodels.formula.api as smf
from tqdm import tqdm
import argparse
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler



def data_prep_melt(feature_path, ptr_path):

    features = pd.read_csv(feature_path, sep="\t")
    features = features.drop_duplicates(subset=['EnsemblGeneID'])
    print(features.shape)
    if feature_path == "../data/paper/Table_EV6.tsv":
        features = features.iloc[:, 0:208]

    ptr = pd.read_csv(ptr_path, sep="\t")
    print(ptr.shape)
    ptr = ptr[[col for col in ptr.columns if "mRNA" not in col]]
    ptr = ptr[[col for col in ptr.columns if "protein" not in col]]
    
    ptr = ptr[ptr['EnsemblGeneID'].isin(features['EnsemblGeneID'])]
    print(ptr.shape)

    if args.test:
        features = features.iloc[:100]
        ptr     = ptr.iloc[:100]
    
    id_vars = ptr.columns[:4]
    value_vars = ptr.columns[4:]
    ptr_long = ptr.melt(
        id_vars=id_vars, value_vars=value_vars, var_name="tissue", value_name="PTR"
    )
    ptr_long["tissue"] = ptr_long["tissue"].str.replace("_PTR", "", regex=False)
    ptr_long["PTR"] = pd.to_numeric(ptr_long["PTR"], errors="coerce")
    ptr_long = ptr_long.dropna(subset=["PTR"])

    cols_to_drop = [
        col
        for col in ["GeneName", "EnsemblTranscriptID", "EnsemblProteinID"]
        if col in features.columns
    ]
    features = features.drop(columns=cols_to_drop)

    cols_to_drop_ptr = [
        col
        for col in ["GeneName", "EnsemblTranscriptID", "EnsemblProteinID"]
        if col in ptr_long.columns
    ]
    ptr_long = ptr_long.drop(columns=cols_to_drop_ptr)

    return features, ptr_long




def lasso_model(features, ptr_long):
    # Merge data
    merged = ptr_long.merge(features, on="EnsemblGeneID")

    # Drop features that are all zero
    zero_cols = features.columns[(features == 0).all()]
    print(f"Dropping features with all zero values: {list(zero_cols)}")
    features = features.drop(columns=zero_cols)

    # Store predictions
    predicted_ptr = np.zeros(len(merged))
    coefs_list = []

    # Prepare feature matrix and target
    merged_columns = merged.columns.str.replace(".", "_", regex=False)
    merged.columns = merged_columns

    if "GeneName" in merged.columns:
        merged = merged.drop(columns=["GeneName"])
        
    # Cross-validation
    kf = KFold(n_splits=10, shuffle=True, random_state=42)

    for train_idx, test_idx in tqdm(kf.split(merged), total=10, desc="Cross-validation folds"):
        train = merged.iloc[train_idx]
        test = merged.iloc[test_idx]

        X_train = train.drop(columns=["PTR", "EnsemblGeneID"], errors="ignore")
        X_test = test.drop(columns=["PTR", "EnsemblGeneID"], errors="ignore")

        # One-hot encode tissue if present
        if "tissue" in X_train.columns:
            X_train = pd.get_dummies(X_train, columns=["tissue"], drop_first=True)
            X_test = pd.get_dummies(X_test, columns=["tissue"], drop_first=True)

            # Align test to train columns
            X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

        y_train = train["PTR"].values
        y_test = test["PTR"].values

        # Fit LassoCV on training fold
        lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
        lasso.fit(X_train, y_train)

        # Predict on test fold
        predicted_ptr[test_idx] = lasso.predict(X_test)

        # Save coefficients
        coefs = pd.Series(lasso.coef_, index=X_train.columns)
        coefs_list.append(coefs)

    # Save predictions
    ptr_long["predicted_PTR"] = predicted_ptr

    return coefs_list, ptr_long


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run mixed model analysis")
    parser.add_argument("feature_path", type=str, help="Path to the feature file")
    parser.add_argument("ptr_path", type=str, help="Path to the PTR file")
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    feature_filename = os.path.basename(args.feature_path).split(".")[0]
    ptr_filename = os.path.basename(args.ptr_path).split(".")[0]

    if args.test:
        test_suffix = "_test"
    test_suffix = ""

    # Prepare data
    features, ptr_long = data_prep_melt(args.feature_path, args.ptr_path)

    # Run model
    coefs_list, ptr_pred = lasso_model(features, ptr_long)

    # Save outputs with descriptive filenames
    np.save(f"../data/coefs_{feature_filename}_lasso{test_suffix}.npy", coefs_list)
    ptr_pred.to_csv(f"../data/ptr_pred_{feature_filename}_lasso{test_suffix}.tsv", sep="\t", index=False)