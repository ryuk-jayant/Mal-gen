import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("dataset_malwares.csv")

X = df.select_dtypes(include='number')
X=X.drop('Malware',axis=1)
y = df['Malware']

model = RandomForestClassifier(n_estimators=150)
model.fit(X, y)

importances = pd.Series(model.feature_importances_, index=X.columns)
top10 = importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(8,6))
top10.plot(kind='bar')
plt.title("Top 10 Feature Importances (Random Forest)")
plt.tight_layout()
plt.show()
