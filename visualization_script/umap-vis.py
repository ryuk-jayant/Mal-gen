import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import umap

# Load dataset
df = pd.read_csv("dataset_malwares.csv")

# Separate numeric features & labels
X = df.select_dtypes(include='number')
y = df["Malware"]    # Change if needed

# Scale the features
scaled = StandardScaler().fit_transform(X)

# Run UMAP
reducer = umap.UMAP(
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    metric='euclidean'
)

embedding = reducer.fit_transform(scaled)

# Plot
plt.figure(figsize=(8, 6))
plt.scatter(embedding[:, 0], embedding[:, 1], c=y, cmap="coolwarm", alpha=0.7)
plt.title("UMAP Malware Embedding (2D)")
plt.xlabel("UMAP1")
plt.ylabel("UMAP2")
plt.tight_layout()
plt.show()
