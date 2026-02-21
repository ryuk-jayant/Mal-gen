import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier


#CONFIGS 

CSV_PATH = "dataset_malwares.csv"     # Synthatic-generator\gan_synthetic_samples.csv
LABEL_COL = "Malware"                   

OUTPUT_DIR = "synthatic-visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("[+] Loading dataset...")
df = pd.read_csv(CSV_PATH)

# if LABEL_COL not in df.columns:
#     raise ValueError(f"Label column '{LABEL_COL}' not found in CSV!")


# Select numerical features only
numeric_df = df.select_dtypes(include='number')
X = numeric_df.copy()
# y = df[LABEL_COL]

print(f"[+] Loaded {df.shape[0]} samples with {df.shape[1]} features.")
print(f"[+] Numerical features used: {X.shape[1]}")
print(df.head())

##............................................................           1. FEATURE CORRELATION HEATMAP

# print("[+] Generating Correlation Heatmap...")

# corr = X.corr()

# plt.figure(figsize=(14, 12))
# plt.imshow(corr, cmap="viridis", interpolation="nearest")
# plt.title("Feature Correlation Heatmap")
# plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=5)
# plt.yticks(range(len(corr.columns)), corr.columns, fontsize=5)
# plt.colorbar()
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", dpi=300)
# plt.close()


##............................................................           2. PCA 2D VISUALIZATION

# print("[+] Running PCA...")

# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# pca = PCA(n_components=2)
# pca_result = pca.fit_transform(X_scaled)

# plt.figure(figsize=(8, 6))
# plt.scatter(pca_result[:, 0], pca_result[:, 1], c=y, cmap="coolwarm", alpha=0.7)
# plt.title("PCA Visualization (2D)")
# plt.xlabel("PC1")
# plt.ylabel("PC2")
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/pca_2d.png", dpi=300)
# plt.close()


##............................................................           3. t-SNE EMBEDDING (2D)
# print("[+] Running t-SNE (this may take a few minutes)...")

# tsne = TSNE(n_components=2, perplexity=30, learning_rate=200)
# tsne_result = tsne.fit_transform(X_scaled)

# plt.figure(figsize=(8, 6))
# plt.scatter(tsne_result[:, 0], tsne_result[:, 1], c=y, cmap="coolwarm", alpha=0.7)
# plt.title("t-SNE Malware Embedding (2D)")
# plt.xlabel("Dim 1")
# plt.ylabel("Dim 2")
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/tsne_2d.png", dpi=300)
# plt.close()


##............................................................           4. FEATURE HISTOGRAMS (PER FEATURE)

# print("[+] Generating Histogram Plots...")

# hist_dir = f"{OUTPUT_DIR}/feature_histograms"
# os.makedirs(hist_dir, exist_ok=True)

# for col in X.columns:
#     plt.figure(figsize=(6, 4))
#     plt.hist(X[col], bins=40)
#     plt.title(f"Distribution of {col}")
#     plt.tight_layout()
#     plt.savefig(f"{hist_dir}/{col}.png", dpi=200)
#     plt.close()


##............................................................           5. MALWARE vs BENIGN FEATURE DIFFERENCE

# print("[+] Calculating class-wise feature differences...")

# mal_means = X[y == 1].mean()
# ben_means = X[y == 0].mean()

# diff = (mal_means - ben_means).abs().sort_values(ascending=False)
# top10 = diff.head(10)

# plt.figure(figsize=(8, 6))
# plt.bar(top10.index, top10.values)
# plt.xticks(rotation=45, fontsize=8)
# plt.title("Top 10 Features Differentiating Malware vs Benign")
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/top10_feature_diff.png", dpi=300)
# plt.close()


##............................................................RANDOM FOREST FEATURE IMPORTANCE

# print("[+] Training Random Forest for Feature Importance...")

# model = RandomForestClassifier(n_estimators=200)
# model.fit(X, y)

# importances = pd.Series(model.feature_importances_, index=X.columns)
# top10_imp = importances.sort_values(ascending=False).head(10)

# plt.figure(figsize=(8, 6))
# top10_imp.plot(kind='bar')
# plt.title("Top 10 Important Features (Random Forest)")
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=300)
# plt.close()


## END.........................................................


print("\n[+] All visualizations saved to /visualizations/")
print("[+] Master script execution completed successfully!")
