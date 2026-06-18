from bm3d import bm3d, BM3DProfile  # BM3D filter: a state-of-the-art algorithm for image denoising using block-matching and collaborative filtering.
import cv2 as cv  # OpenCV: used to load, preprocess, and handle images before and after denoising (e.g., reading files, converting color spaces).
import matplotlib.pyplot as plt  # Matplotlib: helpful for visualizing noisy vs. denoised images side by side.
import numpy as np  # NumPy: provides efficient array operations for manipulating image data, noise generation, normalization, etc.
import math #provides several mathematical functions
from skimage.metrics import peak_signal_noise_ratio, structural_similarity #PSNR e SSIM metrics to image evaluation
from skimage.restoration import estimate_sigma
import deepinv as dinv #Library that provides several pretrained denoisers, including DnCNN
import torch
import torch.nn.functional as F
import scipy.stats as st
from scipy.io import loadmat
import time

Noise_Parameters = loadmat("hologic-noise-parameters/Noise_Parameters_Hologic_DM.mat") #Getting the noise parameters from the true equipment

#factors = [1, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.6, 0.55, 0.50]
factors = [100, 50, 25]
ke = 1
xi_s = 0
xi_e = Noise_Parameters['xi_e'][0][0]
Tau = Noise_Parameters['Tau'][0][0]
xi_q = Noise_Parameters['xi_qi']
xi_q = xi_q[:, ::-1]

################-------------DScCP-------------####################
device = 'cuda' if torch.cuda.is_available() else 'cpu'
DScCP = dinv.models.DScCP(pretrained='download')
DScCP = DScCP.to(device)
DScCP.eval()
inference_time = []

for j in range(0,100):
    for i in range(0,5):
        for factor in factors:
            img = np.load(f"vct-denoising/ROI_{j}_smc_PG_{factor}dose_rlz{i}.npy")
            img = img - Tau
            img = img.astype(np.float32, copy=False)
            m = img.min()
            M = img.max()
            #sigma = xi_e / (M - m)
            img_norm = (img - m) / (M - m)
            sigma = np.mean(estimate_sigma(img_norm, channel_axis=None))
        
            img_norm_tensor = torch.from_numpy(img_norm).float()
            img_norm_tensor = img_norm_tensor.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
            img_norm_tensor = img_norm_tensor.repeat(1, 3, 1, 1)         # (1,3,H,W)
            img_norm_tensor = img_norm_tensor.to(device)

            start = time.perf_counter()
            with torch.inference_mode():
                tensor_denoised_dsccp = DScCP(img_norm_tensor,sigma = sigma)
            end = time.perf_counter()
            inference_time.append(end - start)
        
            tensor_denoised_dsccp = tensor_denoised_dsccp.mean(dim=1, keepdim=True)   # (B, 1, H, W)
            img_denoised = (tensor_denoised_dsccp.squeeze(0).squeeze(0).detach().cpu().numpy())
            img_denoised = img_denoised * (M - m) + m
            img_denoised = img_denoised + Tau
            img_denoised = img_denoised.astype(np.uint16, copy=False)
        
            np.save(f"OutputDenoisePGDSCCP/ROI_{j}_smc_PG_{factor}_dose_denoised_dsccp_rlz{i}.npy", img_denoised)
        progress = (i + 1) / 100
        filled = int(40 * progress)
        bar = "█" * filled + "-" * (40 - filled)
        print(f"\rProgresso: |{bar}| {progress*100:6.2f}% ({i+1}/{100})",
                  end="", flush=True)
    
media = np.mean(inference_time)
desvio_pop = np.std(inference_time)# populacional
desvio_amostral = np.std(inference_time, ddof=1)

print(f"Tempo de execução média: {media:.6f} segundos")
print(f"Tempo de execução devio populacional: {desvio_pop:.6f} segundos")
print(f"Tempo de execução desvio amostral: {desvio_amostral:.6f} segundos")