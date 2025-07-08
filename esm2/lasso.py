from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import os


def load_data_and_prepare(embeddings_path, targets_path):
    if not os.path.exists(embeddings_path):
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")
    if not os.path.exists(targets_path):
        raise FileNotFoundError(f"Targets file not found: {targets_path}")

    # Load data as DataFrames with headers to access columns by name
    X = pd.read_csv(embeddings_path, sep="\t", low_memory=False)
    y_df = pd.read_csv(targets_path, sep="\t", low_memory=False)

    y_df = y_df.drop(columns=["GeneName", "EnsemblTranscriptID", "EnsemblProteinID"], errors='ignore')

    # Check if EnsemblGeneID column exists in both dataframes
    if "EnsemblGeneID" not in X.columns or "EnsemblGeneID" not in y_df.columns:
        raise ValueError("EnsemblGeneID column not found in one or both datasets")

    # Filter y to only include IDs that are present in X
    common_ids = set(X["EnsemblGeneID"]).intersection(set(y_df["EnsemblGeneID"]))
    y_df = y_df[y_df["EnsemblGeneID"].isin(common_ids)]
    X = X[X["EnsemblGeneID"].isin(common_ids)]

    # Ensure the rows are in the same order
    X = X.set_index("EnsemblGeneID")
    y_df = y_df.set_index("EnsemblGeneID")
    y_df = y_df.reindex(X.index)

    # Extract features and target (first 208 columns from y)
    X = X.values  # Keep all columns from embeddings
    y = y_df.iloc[:, :208].values  # Select only first 208 columns from targets

    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, y


# Load ESM-2 embeddings and targets
X, y = load_data_and_prepare(
    "../../data/esm2/esm2_t33_650M_UR50D_embeddings_450.tsv",
    "../../data/paper/Table_EV6.tsv",
)

# Print dimensions of the data
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Lasso regression model
lasso = Lasso(alpha=0.01)  # alpha = λ, adjust based on performance
lasso.fit(X_train, y_train)

# Predict and evaluate
y_pred = lasso.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

print(f"MSE: {mse}")
print(f"Number of non-zero features: {np.sum(lasso.coef_ != 0)}")
