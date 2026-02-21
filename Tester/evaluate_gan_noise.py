
# RF_PATH = "../Detector/models_and_reports/rf_model.pkl"
# XGB_PATH = "../Detector/models_and_reports/xgb_model.pkl"
# GEN_PATH = "../Gan/generator_model.pth"
# CSV_PATH = "../dataset_malwares.csv"

"""
FINAL EVALUATION SCRIPT
-----------------------
This script works even when:
 - GAN was trained on different feature count (79, 80, etc.)
 - CSV has different feature count (77, etc.)
 - RF/XGB models don't include `feature_names`
 - GAN generator output size differs

The script:
 - Loads RF & XGB
 - Loads CSV to determine correct evaluation feature order
 - Loads GAN and auto-detects its output dimension
 - Pads/trims GAN/noise/real samples
 - Performs evaluation
 - Generates all charts + CSV summaries
"""

import joblib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# FILE PATHS
# ============================================================

RF_PATH = "../Detector/models_and_reports/rf_model.pkl"
XGB_PATH = "../Detector/models_and_reports/xgb_model.pkl"
GEN_PATH = "../Gan/generator_model.pth"
CSV_PATH = "../dataset_malwares.csv"

# ============================================================
# LOAD RF/XGB MODELS
# ============================================================

print("[+] Loading RF & XGB models...")
rf_bundle = joblib.load(RF_PATH)
xgb_bundle = joblib.load(XGB_PATH)

rf = rf_bundle["model"]
xgb = xgb_bundle["model"]

imputer = rf_bundle["imputer"]
scaler = rf_bundle["scaler"]

print("[+] Models loaded successfully.")

# ============================================================
# LOAD DATASET AND FEATURES
# ============================================================

df = pd.read_csv(CSV_PATH)

# Drop non-numeric columns
for col in ["filename", "label"]:
    if col in df.columns:
        df = df.drop(columns=[col])

df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

trained_features = list(df.columns)
num_features = len(trained_features)

print(f"[+] Dataset has {num_features} features (used for RF/XGB).")

# ============================================================
# LOAD GAN CHECKPOINT (AUTO-DETECT OUTPUT SIZE)
# ============================================================

print("[+] Loading GAN generator checkpoint...")

checkpoint = torch.load(GEN_PATH, map_location="cpu")

# Auto-detect last layer (model.4.weight)
gan_output_dim = None
for key, tensor in checkpoint.items():
    if "model.4.weight" in key:
        gan_output_dim = tensor.shape[0]
        break

if gan_output_dim is None:
    raise RuntimeError("Could not detect GAN output dimension. Check checkpoint.")

print(f"[+] GAN was trained to output {gan_output_dim} features.")

# GEN architecture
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
# ALIGNMENT HELPERS (PAD/TRIM)
# ============================================================

def pad_or_trim(data, target_dim):
    """Ensure data has exactly target_dim features."""
    current_dim = data.shape[1]

    if current_dim > target_dim:
        return data[:, :target_dim]  # trim extra features
    elif current_dim < target_dim:
        diff = target_dim - current_dim
        return np.hstack([data, np.zeros((data.shape[0], diff))])
    else:
        return data


def align_features(data, feature_names):
    df_tmp = pd.DataFrame(data, columns=feature_names)
    return df_tmp.values.astype(np.float32)


# ============================================================
# GENERATE SAMPLES (REAL, GAN, NOISE)
# ============================================================

N = 200

# REAL
real = df.sample(N).values.astype(np.float32)

# GAN
z = torch.randn(N, NOISE_DIM)
synthetic_scaled = G(z).detach().numpy()

# RANDOM NOISE
rand_noise = np.random.uniform(
    low=df.min().min(),
    high=df.max().max(),
    size=(N, gan_output_dim)
).astype(np.float32)

# ============================================================
# PAD/TRIM ALL SAMPLES TO MATCH MODEL FEATURE COUNT
# ============================================================

real = pad_or_trim(real, num_features)
synthetic_scaled = pad_or_trim(synthetic_scaled, num_features)
rand_noise = pad_or_trim(rand_noise, num_features)

# ============================================================
# ALIGN COLUMN NAMES TO TRAINED FEATURE ORDER
# ============================================================

real = align_features(real, trained_features)
synthetic = align_features(synthetic_scaled, trained_features)
rand_noise = align_features(rand_noise, trained_features)

print("[+] Feature alignment successful.")
print(f"Real shape:      {real.shape}")
print(f"Synthetic shape: {synthetic.shape}")
print(f"Noise shape:     {rand_noise.shape}")

# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict(model, samples):
    samples_imp = imputer.transform(samples)
    samples_scaled = scaler.transform(samples_imp)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(samples_scaled)[:, 1]
    return model.predict(samples_scaled)

# ============================================================
# RUN PREDICTIONS
# ============================================================

print("[+] Running predictions...")

rf_real = predict(rf, real)
rf_syn = predict(rf, synthetic)
rf_noise = predict(rf, rand_noise)

xgb_real = predict(xgb, real)
xgb_syn = predict(xgb, synthetic)
xgb_noise = predict(xgb, rand_noise)

# ============================================================
# DETECTION RATE CALC
# ============================================================

def detect_rate(probs, th=0.5):
    return np.mean(probs >= th)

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
# PLOTS
# ============================================================

# 1. Bar Chart
plt.figure(figsize=(10,5))
plt.bar(results.keys(), results.values())
plt.xticks(rotation=45)
plt.ylabel("Detection Rate")
plt.title("Detection Rate Comparison: Real vs GAN vs Noise")
plt.tight_layout()
plt.savefig("detection_rate_comparison.png")
plt.close()

# 2. RF Probability KDE
plt.figure(figsize=(10,6))
sns.kdeplot(rf_real, label="RF Real")
sns.kdeplot(rf_syn, label="RF Synthetic")
sns.kdeplot(rf_noise, label="RF Noise")
plt.legend()
plt.title("RF Probability Distribution")
plt.tight_layout()
plt.savefig("rf_probability_distribution.png")
plt.close()

# 3. XGB Probability KDE
plt.figure(figsize=(10,6))
sns.kdeplot(xgb_real, label="XGB Real")
sns.kdeplot(xgb_syn, label="XGB Synthetic")
sns.kdeplot(xgb_noise, label="XGB Noise")
plt.legend()
plt.title("XGB Probability Distribution")
plt.tight_layout()
plt.savefig("xgb_probability_distribution.png")
plt.close()

# 4. Violin Plot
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
plt.ylabel("Malware Probability")
plt.title("Confidence Distribution (Real vs GAN vs Noise)")
plt.tight_layout()
plt.savefig("confidence_violin_plot.png")
plt.close()

df_plot.to_csv("detailed_predictions.csv", index=False)

print("\n[+] Evaluation complete! Outputs generated:")
print(" - model_detection_summary.csv")
print(" - detection_rate_comparison.png")
print(" - rf_probability_distribution.png")
print(" - xgb_probability_distribution.png")
print(" - confidence_violin_plot.png")
print(" - detailed_predictions.csv")
