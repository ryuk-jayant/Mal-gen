import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dataset_malwares.csv")
numeric = df.select_dtypes(include='number')
y = df['Malware']

mal = numeric[y == 1].mean()
ben = numeric[y == 0].mean()

diff = (mal - ben).abs().sort_values(ascending=False)[:10]  # Top 10 differing features

plt.figure(figsize=(8,6))
plt.bar(diff.index, diff.values)
plt.title("Top 10 Features Differentiating Malware vs Benign")
plt.xticks(rotation=45, fontsize=8)
plt.tight_layout()
plt.show()
