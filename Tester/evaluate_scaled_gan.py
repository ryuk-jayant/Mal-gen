

import joblib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Load RF/XGB models 

print("[+] Loading RF/XGB models...")
rf_bundle = joblib.load("../Detector/models_and_reports/rf_model.pkl")
xgb_bundle = joblib.load("../Detector/models_and_reports/xgb_model.pkl")

rf = rf_bundle["model"]
xgb = xgb_bundle["model"]
imputer = rf_bundle["imputer"]
scaler = rf_bundle["scaler"]

num_features = imputer.statistics_.shape[0]
print(f"[+] Models expect {num_features} features.")


# Load rawdataset and scale it


df = pd.read_csv("../dataset_malwares.csv")

for col in ["filename", "label","Malware","Name"]:
    if col in df.columns:
        df = df.drop(columns=[col])

df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

X_raw = df.values.astype(np.float32)
X_imputed = imputer.transform(X_raw)
X_scaled = scaler.transform(X_imputed)

print("[+] Dataset loaded and scaled.")


# Load GAN Generator
print("[+] Loading scaled GAN generator...")

class Generator(torch.nn.Module):
    def __init__(self, noise_dim, output_dim):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(noise_dim, 128),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Linear(128, 256),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Linear(256, output_dim)
        )
    def forward(self, z):
        return self.net(z)

noise_dim = 32
G = Generator(noise_dim, num_features)

G.load_state_dict(torch.load("../Ganv2/generator_scaled.pth", map_location="cpu"))
G.eval()

print("[+] Scaled GAN loaded successfully.")


# Generate Real, GAN, and Random Noise samples

N = 200

real_scaled = X_scaled[:N]   #

# GAN synthetic sample generation
z = torch.randn(N, noise_dim)
synthetic_scaled = G(z).detach().numpy()

#noise samples
rand_noise_scaled = np.random.normal(
    loc=0.0, scale=1.0, size=(N, num_features)
).astype(np.float32)

print("[+] Samples prepared.")
print("Shapes:", real_scaled.shape, synthetic_scaled.shape, rand_noise_scaled.shape)


#Prediction function 
def predict(model, X):
    X_imp = imputer.transform(X)      
    X_scaled = scaler.transform(X_imp)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_scaled)[:, 1]
    return model.predict(X_scaled)


#run predictions

print("[+] Running predictions...")

rf_real = predict(rf, real_scaled)
rf_syn  = predict(rf, synthetic_scaled)
rf_noise = predict(rf, rand_noise_scaled)

xgb_real = predict(xgb, real_scaled)
xgb_syn  = predict(xgb, synthetic_scaled)
xgb_noise = predict(xgb, rand_noise_scaled)


#detection rates of each type of sample
def detect_rate(p, th=0.5):
    return np.mean(p >= th)

results = {
    "RF Real": detect_rate(rf_real),
    "RF Synthetic": detect_rate(rf_syn),
    "RF Noise": detect_rate(rf_noise),
    "XGB Real": detect_rate(xgb_real),
    "XGB Synthetic": detect_rate(xgb_syn),
    "XGB Noise": detect_rate(xgb_noise),
}

print("\n------- DETECTION RATES ------")
for k, v in results.items():
    print(f"{k}: {v:.3f}")

pd.DataFrame([results]).to_csv("model_detection_summary_scaled.csv", index=False)

# ============================================================
# PLOTS
# ============================================================

# Bar Charts
plt.figure(figsize=(10,5))
plt.bar(results.keys(), results.values())
plt.xticks(rotation=45)
plt.ylabel("Detection Rate")
plt.title("Detection Rate Comparison (Scaled GAN)")
plt.tight_layout()
plt.savefig("scaled_detection_rate_comparison.png")
plt.close()

# RF KDEs
plt.figure(figsize=(10,6))
sns.kdeplot(rf_real, label="RF Real")
sns.kdeplot(rf_syn, label="RF Synthetic")
sns.kdeplot(rf_noise, label="RF Noise")
plt.legend()
plt.title("RF Probability Distribution (Scaled GAN)")
plt.tight_layout()
plt.savefig("scaled_rf_probability_distribution.png")
plt.close()

# XGB KDEs
plt.figure(figsize=(10,6))
sns.kdeplot(xgb_real, label="XGB Real")
sns.kdeplot(xgb_syn, label="XGB Synthetic")
sns.kdeplot(xgb_noise, label="XGB Noise")
plt.legend()
plt.title("XGB Probability Distribution (Scaled GAN)")
plt.tight_layout()
plt.savefig("scaled_xgb_probability_distribution.png")
plt.close()

# Violin Plot
df_plot = pd.DataFrame({
    "RF Real": rf_real,
    "RF Synthetic": rf_syn,
    "RF Noise": rf_noise,
    "XGB Real": xgb_real,
    "XGB Synthetic": xgb_syn,
    "XGB Noise": xgb_noise,
})

plt.figure(figsize=(12,6))
sns.violinplot(data=df_plot)
plt.xticks(rotation=45)
plt.ylabel("Predicted Malware Probability")
plt.title("Confidence Distribution (Scaled GAN)")
plt.tight_layout()
plt.savefig("scaled_confidence_violin_plot.png")
plt.close()

df_plot.to_csv("scaled_detailed_predictions.csv", index=False)

print("\n[+] Evaluation complete! Files saved:")
print(" - model_detection_summary_scaled.csv")
print(" - scaled_detection_rate_comparison.png")
print(" - scaled_rf_probability_distribution.png")
print(" - scaled_xgb_probability_distribution.png")
print(" - scaled_confidence_violin_plot.png")
print(" - scaled_detailed_predictions.csv")
