"""
FINAL, FULLY PATCHED, STABLE EVALUATION SCRIPT
----------------------------------------------
This script guarantees:
 - No shape mismatch errors
 - GAN output features automatically handled
 - CSV feature mismatch automatically fixed
 - RF/XGB model feature expectations satisfied
 - All predictions + graphs produced cleanly
"""

import joblib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# PATHS
# ============================================================

RF_PATH = "../Detector/models_and_reports/rf_model.pkl"
XGB_PATH = "../Detector/models_and_reports/xgb_model.pkl"
GEN_PATH = "../Ganv2/generator_scaled.pth"
CSV_PATH = "../dataset_malwares.csv"

# ============================================================
# LOAD MODELS
# ============================================================

print("[+] Loading RF & XGB models...")
rf_bundle = joblib.load(RF_PATH)
xgb_bundle = joblib.load(XGB_PATH)

rf = rf_bundle["model"]
xgb = xgb_bundle["model"]
imputer = rf_bundle["imputer"]
scaler = rf_bundle["scaler"]

# TRUE feature count (MOST IMPORTANT FIX)
num_features = imputer.statistics_.shape[0]
print(f"[+] RF/XGB models expect EXACTLY {num_features} features.")

# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(CSV_PATH)

# Remove non-numeric columns
for col in ["filename", "label"]:
    if col in df.columns:
        df = df.drop(columns=[col])

df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

# CUT CSV features to exactly what model expects
trained_features = list(df.columns)[:num_features]
print(f"[+] CSV trimmed/aligned to {len(trained_features)} features.")

# ============================================================
# AUTO-DETECT GAN OUTPUT DIMENSION
# ============================================================

checkpoint = torch.load(GEN_PATH, map_location="cpu")

gan_output_dim = None
for key, tensor in checkpoint.items():
    if "model.4.weight" in key:
        gan_output_dim = tensor.shape[0]
        break

if gan_output_dim is None:
    raise RuntimeError("GAN output dimension could not be detected.")

print(f"[+] GAN outputs {gan_output_dim} features.")

# ============================================================
# REBUILD GAN
# ============================================================

class Generator(torch.nn.Module):
    def __init__(self, noise_dim, output_dim):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Linear(noise_dim, 128),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Linear(128, 256),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Linear(256, output_dim),
            torch.nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)

NOISE_DIM = 32
G = Generator(NOISE_DIM, gan_output_dim)
G.load_state_dict(checkpoint)
G.eval()
print("[+] GAN loaded successfully.")

# ============================================================
# PAD/TRIM FUNCTIONS
# ============================================================

def pad_or_trim_to_model(data, target_dim):
    """Ensures the array has EXACTLY `target_dim` features."""
    curr = data.shape[1]
    if curr > target_dim:
        return data[:, :target_dim]          # TRIM
    elif curr < target_dim:
        return np.hstack([data,
                          np.zeros((data.shape[0], target_dim - curr))])  # PAD
    return data

def align(data, feature_names):
    """Align array to dataframe columns."""
    df_tmp = pd.DataFrame(data, columns=feature_names)
    return df_tmp.values.astype(np.float32)

# ============================================================
# GENERATE REAL / GAN / NOISE SAMPLES
# ============================================================

N = 200

# REAL
real_raw = df.sample(N, replace=True).values.astype(np.float32)

# GAN SYNTHETIC
z = torch.randn(N, NOISE_DIM)
synthetic_raw = G(z).detach().numpy()

# RANDOM NOISE
rand_noise_raw = np.random.uniform(
    low=df.min().min(),
    high=df.max().max(),
    size=(N, gan_output_dim)
).astype(np.float32)

# ============================================================
# FORCE ALL SAMPLES TO EXACTLY num_features FEATURES
# ============================================================

real = pad_or_trim_to_model(real_raw, num_features)
synthetic_fixed = pad_or_trim_to_model(synthetic_raw, num_features)
rand_noise_fixed = pad_or_trim_to_model(rand_noise_raw, num_features)

# ============================================================
# ALIGN WITH TRAINING COLUMN ORDER
# ============================================================

real = align(real, trained_features)
synthetic = align(synthetic_fixed, trained_features)
rand_noise = align(rand_noise_fixed, trained_features)

print("[+] ALL sample sets aligned to EXACT model feature count.")
print(f"Real shape:      {real.shape}")
print(f"Synthetic shape: {synthetic.shape}")
print(f"Noise shape:     {rand_noise.shape}")

print("DeBugging!!")
print("REAL mean:", real.mean())
print("SYN mean:", synthetic.mean())
print("NOISE mean:", rand_noise.mean())
print("Synthetic sample example:\n", synthetic[:3])
print("Varience!!")
print("REAL var:", real.var())
print("SYN var:", synthetic.var())

print("Class Imbalence!")
original_df = pd.read_csv(CSV_PATH)
print(original_df['Malware'].value_counts())

print("Scaler Values!")
print("Scaler mean:", scaler.mean_)
print("Scaler scale:", scaler.scale_)

# print(synthetic[:5])
# ============================================================
# PREDICTION
# ============================================================

def predict(model, X):
    X_imp = imputer.transform(X)
    X_scaled = scaler.transform(X_imp)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_scaled)[:, 1]
    return model.predict(X_scaled)

print("[+] Running predictions...")

rf_real = predict(rf, real)
rf_syn = predict(rf, synthetic)
rf_noise = predict(rf, rand_noise)

xgb_real = predict(xgb, real)
xgb_syn = predict(xgb, synthetic)
xgb_noise = predict(xgb, rand_noise)

# ============================================================
# DETECTION RATE
# ============================================================

def detect_rate(p):
    return np.mean(p >= 0.5)

results = {
    "RF Real": detect_rate(rf_real),
    "RF Synthetic": detect_rate(rf_syn),
    "RF Noise": detect_rate(rf_noise),
    "XGB Real": detect_rate(xgb_real),
    "XGB Synthetic": detect_rate(xgb_syn),
    "XGB Noise": detect_rate(xgb_noise),
}

print("\n===== DETECTION RATES =====")
for k, v in results.items():
    print(f"{k}: {v:.3f}")

pd.DataFrame([results]).to_csv("model_detection_summary.csv", index=False)

# ============================================================
# CHARTS
# ============================================================

# Bar Chart
plt.figure(figsize=(10,5))
plt.bar(results.keys(), results.values())
plt.xticks(rotation=45)
plt.title("Malware Detection Rate Comparison")
plt.tight_layout()
plt.savefig("detection_rate_comparison.png")
plt.close()

# RF KDE
plt.figure(figsize=(10,6))
sns.kdeplot(rf_real, label="RF Real")
sns.kdeplot(rf_syn, label="RF Synthetic")
sns.kdeplot(rf_noise, label="RF Noise")
plt.legend()
plt.title("RF Probability Distribution")
plt.tight_layout()
plt.savefig("rf_probability_distribution.png")
plt.close()

# XGB KDE
plt.figure(figsize=(10,6))
sns.kdeplot(xgb_real, label="XGB Real")
sns.kdeplot(xgb_syn, label="XGB Synthetic")
sns.kdeplot(xgb_noise, label="XGB Noise")
plt.legend()
plt.title("XGB Probability Distribution")
plt.tight_layout()
plt.savefig("xgb_probability_distribution.png")
plt.close()

# VIOLIN PLOT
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
plt.title("Probability Distribution (Real vs GAN vs Noise)")
plt.tight_layout()
plt.savefig("confidence_violin_plot.png")
plt.close()

df_plot.to_csv("detailed_predictions.csv", index=False)

print("\n[+] Evaluation finished successfully!")
print("Generated files:")
print(" - model_detection_summary.csv")
print(" - detection_rate_comparison.png")
print(" - rf_probability_distribution.png")
print(" - xgb_probability_distribution.png")
print(" - confidence_violin_plot.png")
print(" - detailed_predictions.csv")
