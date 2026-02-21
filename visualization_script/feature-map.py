import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the CSV
df = pd.read_csv('./dataset_malwares.csv')
# Compute correlation matrix for numeric columns
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()

plt.figure(figsize=(10, 8))
plt.imshow(corr)
plt.title("Feature Map (Correlation Heatmap)")
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.tight_layout()
plt.show()
