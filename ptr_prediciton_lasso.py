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

    # Separate ID for merging later
    ids = merged["EnsemblGeneID"].values

    # Drop non-feature columns
    X = merged.drop(columns=["PTR", "EnsemblGeneID", "GeneName"], errors="ignore")

    # One-hot encode 'tissue'
    if "tissue" in X.columns:
        X = pd.get_dummies(X, columns=["tissue"], drop_first=True)

    y = merged["PTR"].values

    # Initialize LassoCV
    lasso = LassoCV(cv=10, random_state=42, max_iter=10000)

    # Fit model
    lasso.fit(X, y)

    # Predictions
    y_pred = lasso.predict(X)

    # Save predictions
    ptr_long["predicted_PTR"] = y_pred

    # Coefficients
    coefs = pd.Series(lasso.coef_, index=X.columns)

    print("Lasso selected", (coefs != 0).sum(), "features.")

    return coefs, ptr_long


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
    coefs_list, ptr_pred = mixed_model(features, ptr_long)

    # Save outputs with descriptive filenames
    np.save(f"../data/coefs_lasso_{feature_filename}{test_suffix}.npy", coefs_list)
    ptr_pred.to_csv(f"../data/ptr_pred_lasso_{feature_filename}{test_suffix}.tsv", sep="\t", index=False)