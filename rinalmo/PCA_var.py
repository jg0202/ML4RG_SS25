import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 🔹 1. Load data
df = pd.read_csv("project01/group04/data/rinalmo/all_embeddings_complete_with_gene_id.tsv", sep="\t")

# 🔹 2. Select embedding columns
r3_cols = [c for c in df.columns if c.startswith("r3")]
r5_cols = [c for c in df.columns if c.startswith("r5")]
emb_cols = r3_cols + r5_cols
X = df[emb_cols]

# 🔹 3. Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 🔹 4. Fit PCA with all components to inspect explained variance
pca_full = PCA()
X_pca_full = pca_full.fit_transform(X_scaled)

# Cumulative explained variance
cumvar = pca_full.explained_variance_ratio_.cumsum()

# 🔄 CHANGE: Better visualization with line + marker + threshold line
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumvar)+1), cumvar, marker='o', label='Cumulative Variance')
plt.axhline(y=0.95, color='r', linestyle='--', label='95% Threshold') #change based on threshold
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Explained Variance Plot")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("project01/group04/data/plots/pca_explained_variance_plot.png", dpi=300)
plt.show()

# 🔄 SUGGESTED: Dynamically choose number of components (e.g. 90% variance)
n_components = next(i for i, val in enumerate(cumvar) if val >= 0.95) + 1  # +1 because index is 0-based
print(f"Number of components to retain 95% variance: {n_components}")
#or manual pick
#n_components = 50  
#print(f"Number of components: {n_components}")

# 🔄 CHANGE: Use dynamic component count instead of hard-coded 50
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)

# Convert PCA result to a DataFrame and save
meta_cols = ["GeneName", "EnsemblTranscriptID", "EnsemblGeneID"]
meta_data = df[meta_cols]
pca_df = pd.DataFrame(X_pca, index=df.index)
pca_df.columns = [f"PC{i+1}" for i in range(pca_df.shape[1])]
combined_df = pd.concat([meta_data, pca_df], axis=1)
combined_df.to_csv("project01/group04/data/rinalmo/embeddings_var.tsv", sep="\t", index=False)
