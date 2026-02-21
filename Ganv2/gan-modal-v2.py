

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib


#Load RF/XGB mode

print("[+] Loading RF/XGB model bundle for scaling...")
rf_bundle = joblib.load("../Detector/models_and_reports/rf_model.pkl")

imputer = rf_bundle["imputer"]
scaler = rf_bundle["scaler"]


#Load raw-dataset

print("[+] Loading dataset...")
df = pd.read_csv("../dataset_malwares.csv")

#Drop non-numeric columns
for col in ["filename", "label","Name","Malware"]:
    if col in df.columns:
        df = df.drop(columns=[col])

df = df.apply(pd.to_numeric, errors="coerce").fillna(0)


print("[+] Applying imputation and scaling...")

X_raw = df.values.astype(np.float32)

X_imputed = imputer.transform(X_raw)

X_scaled = scaler.transform(X_imputed)

print("[+] Shape of scaled training data:", X_scaled.shape)

#loade data in PyTorch
tensor_data = torch.tensor(X_scaled, dtype=torch.float32)
dataset = TensorDataset(tensor_data)
dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

#noise and feature Dimensions
feature_dim = X_scaled.shape[1]
noise_dim = 32

print(f"[+] GAN will be trained on feature_dim = {feature_dim}")



#GAN model
class Generator(nn.Module):
    def __init__(self, noise_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, output_dim)
        )
    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)



G = Generator(noise_dim, feature_dim)
D = Discriminator(feature_dim)

criterion = nn.BCELoss()
opt_G = torch.optim.Adam(G.parameters(), lr=0.0002)
opt_D = torch.optim.Adam(D.parameters(), lr=0.0002)


#Training Loop with 200 epoch
epochs = 200
print("[+] Starting GAN training...")

for epoch in range(epochs):
    for batch in dataloader:
        real = batch[0]

        batch_size = real.size(0)
        valid = torch.ones(batch_size, 1)
        fake = torch.zeros(batch_size, 1)

        
        #Train G
        z = torch.randn(batch_size, noise_dim)
        gen_samples = G(z)

        g_loss = criterion(D(gen_samples), valid)

        opt_G.zero_grad()
        g_loss.backward()
        opt_G.step()

        
        #Train D
        real_loss = criterion(D(real), valid)

        fake_loss = criterion(D(gen_samples.detach()), fake)

        d_loss = (real_loss + fake_loss) / 2

        opt_D.zero_grad()
        d_loss.backward()
        opt_D.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")


#save trained GAN modal
torch.save(G.state_dict(), "generator_scaled.pth")
print("[+] GAN training complete. Saved as generator_scaled.pth")
