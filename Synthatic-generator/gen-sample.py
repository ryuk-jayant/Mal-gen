import torch
import pandas as pd
import numpy as np


# CONFIGURATION

MODEL_PATH = "../Ganv2/generator_scaled.pth"     # Path to saved generator
OUTPUT_CSV = "gan_synthetic_samples.csv"
N= 200               # Number of synthetic samples to generate
LATENT_DIM = 32                 # Latent noise dimension used by GAN 
FEATURE_DIM = 77                 # Number of features 
DEVICE = "cpu"                  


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
G = Generator(noise_dim, FEATURE_DIM)

G.load_state_dict(torch.load("../Ganv2/generator_scaled.pth", map_location="cpu"))
G.eval()

print("[+] Scaled GAN loaded successfully.")


# with torch.no_grad():
#     noise = torch.randn(NUM_SAMPLES, LATENT_DIM).to(DEVICE)
#     synthetic_samples = generator(noise).cpu().numpy()
z = torch.randn(N, noise_dim)
synthetic_scaled = G(z).detach().numpy()
print(f"[+] Generated {N} synthetic samples")


feature_columns = [f"feature_{i}" for i in range(FEATURE_DIM)]
df_synth = pd.DataFrame(synthetic_scaled, columns=feature_columns)
df_synth.to_csv(OUTPUT_CSV, index=False)

print(f"[+] Synthetic samples saved to: {OUTPUT_CSV}")
print("[+] Done")
