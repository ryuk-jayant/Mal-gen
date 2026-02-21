import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

df = pd.read_csv("dataset_malwares.csv")

X = df.select_dtypes(include='number')
y = df['Malware']

X_scaled = StandardScaler().fit_transform(X)

tsne = TSNE(n_components=2, perplexity=30, learning_rate=200)
tsne_result = tsne.fit_transform(X_scaled)

plt.figure(figsize=(8,6))
plt.scatter(tsne_result[:, 0], tsne_result[:, 1], c='y', alpha=0.7)
plt.title("t-SNE Feature Embedding (2D)")
plt.xlabel("Dim 1")
plt.ylabel("Dim 2")
plt.tight_layout()
plt.show()
