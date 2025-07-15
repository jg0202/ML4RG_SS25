#import umap.umap_ as umap
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

#tables

# Replace with your actual file paths
#embedding_df = pd.read_csv("data/esm2/esm2_t33_650M_UR50D_embeddings_1280.tsv", sep="\t")
embedding_df = pd.read_csv("data/rinalmo/rinalmo_embeddings_r5-1280_r3-1280_1024bases.tsv", sep="\t")    
original_df = pd.read_csv("data/paper/Table_EV6.tsv", sep="\t")
merged_df = pd.merge(embedding_df, original_df, on="EnsemblGeneID", how="inner")

# Assuming embedding columns are named like 'logit_0', 'logit_1', ...
embedding_cols = [col for col in merged_df.columns if col.startswith("r3") or col.startswith("r5")]

# For original features: exclude known metadata columns
exclude_cols = ['GeneName', 'EnsemblGeneID', 'EnsemblTranscriptID', 'EnsemblProteinID']
original_feature_cols = [col for col in merged_df.columns if col not in embedding_cols + exclude_cols]

# Extract matrices (numpy arrays)
X_emb_sel = merged_df[embedding_cols].values
X_orig = merged_df[original_feature_cols].values


#Embedding - og. features correlation 

# X_emb_sel: LASSO-selected embedding features (n_samples x n_emb_features)
# X_orig: original biological features from paper (n_samples x n_orig_features)

# Optional: names for features
emb_feature_names = X_emb_sel[1]
orig_feature_names = X_orig[1]

# --- Step 1: Compute correlation matrix ---
# Compute pairwise correlation between each emb and orig feature
corr_matrix = np.corrcoef(X_emb_sel.T, X_orig.T)

n_emb = X_emb_sel.shape[1]
n_orig = X_orig.shape[1]

# Extract only the block: emb (rows) vs orig (cols)
corr_emb_orig = corr_matrix[:n_emb, n_emb:(n_emb+n_orig)]

# Convert to DataFrame for easier handling
corr_df = pd.DataFrame(corr_emb_orig, index=emb_feature_names, columns=orig_feature_names)

# --- Step 2: Plot heatmap ---
plt.figure(figsize=(14, 10))
sns.heatmap(corr_df, cmap='coolwarm', center=0, annot=False)
plt.title("Correlation: LASSO-selected Embedding Features vs Original Biological Features", fontsize=14)
plt.xlabel("Original Features")
plt.ylabel("LASSO-selected Embedding Features")
plt.tight_layout()
plt.savefig("lasso_correlation.png")
plt.show()

# --- Step 3: Top-3 correlated original features for each embedding feature ---
top_k = 3
top_corrs = {}

for emb_feat in corr_df.index:
    sorted_corrs = corr_df.loc[emb_feat].abs().sort_values(ascending=False)
    top_features = sorted_corrs.head(top_k).index.tolist()
    top_corrs[emb_feat] = top_features

top_corrs_df = pd.DataFrame.from_dict(top_corrs, orient='index', columns=[f"Top_{i+1}" for i in range(top_k)])

# Print the summary table
print("\nTop 3 Correlated Original Features per LASSO-selected Embedding Feature:\n")
print(top_corrs_df)

# Optional: save results
# corr_df.to_csv("correlation_matrix.csv")
# top_corrs_df.to_csv("top3_correlations.csv")

'''
#UMAP

# X_selected: your matrix with only LASSO-selected features, shape (n_samples, n_selected_features)
# y: optional, target values or labels for coloring

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
embedding_2d = reducer.fit_transform(X_selected)

plt.figure(figsize=(10, 7))
scatter = plt.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=y, cmap='viridis', s=30, alpha=0.8)
plt.colorbar(scatter, label='Your label or target')
plt.title('UMAP on LASSO-selected features')
plt.xlabel('UMAP1')
plt.ylabel('UMAP2')
plt.show()
'''