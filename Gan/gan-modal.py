"""
GAN for Tabular Feature Generation (Malware Static Features)
-------------------------------------------------------------

This script:
1. Loads malware_dataset.csv
2. Splits out the feature matrix (X)
3. Scales the features to [-1, 1]
4. Builds a simple MLP-based GAN
5. Trains the GAN
6. Saves:
   - generator model
   - synthetic samples
   - training loss curves

Requirements:
pip install pandas numpy scikit-learn torch matplotlib
"""

import pandas as pd
import numpy as np
import torch
print(torch.__version__)
print(torch.version.cuda)
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# ============================================================
# STEP 1: Load CSV
# ============================================================

CSV_PATH = "../dataset_malwares.csv"
df = pd.read_csv(CSV_PATH)
print(f"Loaded dataset with shape: {df.shape}")

# Remove non-numeric columns
if "filename" in df.columns:
    df = df.drop(columns=["filename"])

# If label exists, drop it — GAN is unsupervised
if "Malware" in df.columns:
    df = df.drop(columns=["Malware","Name"])

# Convert to numeric
df = df.apply(pd.to_numeric, errors="coerce").fillna(0)

feature_names = df.columns
data = df.values.astype(np.float32)

print(f"Feature matrix shape: {data.shape}")

# ============================================================
# STEP 2: Normalize features to [-1, 1]
# ============================================================

scaler = MinMaxScaler(feature_range=(-1, 1))
data_scaled = scaler.fit_transform(data)
data_tensor = torch.tensor(data_scaled, dtype=torch.float32)

# Dimensions
num_features = data_tensor.shape[1]
noise_dim = 32  # size of random noise input

print(f"Training GAN on {num_features} features.")


# ============================================================
# STEP 3: Define Generator and Discriminator
# ============================================================

class Generator(nn.Module):
    def __init__(self, noise_dim, output_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(noise_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, output_dim),
            nn.Tanh()  # generator output must be scaled to [-1, 1]
        )
    def forward(self, z):
        return self.model(z)


class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()  # binary classification: real/fake
        )
    def forward(self, x):
        return self.model(x)


G = Generator(noise_dim, num_features)
D = Discriminator(num_features)

# ============================================================
# STEP 4: Loss and Optimizers
# ============================================================

criterion = nn.BCELoss()
opt_G = torch.optim.Adam(G.parameters(), lr=0.0002)
opt_D = torch.optim.Adam(D.parameters(), lr=0.0002)

# Convert dataset to Tensor
dataset = data_tensor
batch_size = 64

# ============================================================
# STEP 5: Training Loop
# ============================================================

epochs = 6000  # for quick testing. For paper-level results: 5000–8000
G_losses, D_losses = [], []

print("\nTraining GAN...\n")

for epoch in range(epochs):
    # -----------------------------------------
    # Train Discriminator
    # -----------------------------------------
    idx = np.random.randint(0, dataset.shape[0], batch_size)
    real_samples = dataset[idx]

    real_labels = torch.ones((batch_size, 1))
    fake_labels = torch.zeros((batch_size, 1))

    # Generate fake samples
    z = torch.randn(batch_size, noise_dim)
    fake_samples = G(z).detach()

    # D forward
    real_pred = D(real_samples)
    fake_pred = D(fake_samples)

    d_loss_real = criterion(real_pred, real_labels)
    d_loss_fake = criterion(fake_pred, fake_labels)
    d_loss = d_loss_real + d_loss_fake

    opt_D.zero_grad()
    d_loss.backward()
    opt_D.step()

    # -----------------------------------------
    # Train Generator
    # -----------------------------------------
    z = torch.randn(batch_size, noise_dim)
    fake_samples = G(z)
    target_labels = torch.ones((batch_size, 1))  # generator wants D to output 1

    g_loss = criterion(D(fake_samples), target_labels)

    opt_G.zero_grad()
    g_loss.backward()
    opt_G.step()

    # Save losses
    G_losses.append(g_loss.item())
    D_losses.append(d_loss.item())

    if epoch % 500 == 0:
        print(f"Epoch {epoch}/{epochs}  D_loss={d_loss.item():.4f}  G_loss={g_loss.item():.4f}")

print("Training completed!")


# ============================================================
# STEP 6: Plot Loss Curves
# ============================================================

plt.figure(figsize=(10, 5))
plt.plot(G_losses, label="Generator Loss")
plt.plot(D_losses, label="Discriminator Loss")
plt.title("GAN Training Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("gan_loss_plot.png")
plt.close()

print("[+] Saved loss plot → gan_loss_plot.png")

# ============================================================
# STEP 7: Generate Synthetic Samples
# ============================================================

num_samples = 100
z = torch.randn(num_samples, noise_dim)
generated = G(z).detach().numpy()

# Inverse-transform back to original feature scale
generated_real_scale = scaler.inverse_transform(generated)

synthetic_df = pd.DataFrame(generated_real_scale, columns=feature_names)
synthetic_df.to_csv("synthetic_samples.csv", index=False)

print(f"[+] Saved 100 synthetic samples → synthetic_samples.csv")

# Save generator model
torch.save(G.state_dict(), "generator_model.pth")
print("[+] Saved generator model → generator_model.pth")
