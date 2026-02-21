import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dataset_malwares.csv")
numeric = df.select_dtypes(include='number')

for col in numeric.columns:
    plt.figure(figsize=(6,4))
    plt.hist(numeric[col], bins=40)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()
