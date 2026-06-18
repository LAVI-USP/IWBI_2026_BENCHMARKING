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


def GenAnscombe_inverse_closed_form(D, sigma, alpha=None, g=None):
    """
    Closed-form approximation of the exact unbiased inverse of the
    Generalized Anscombe variance-stabilizing transformation.

    Parameters
    ----------
    D : array_like
        Filtered (denoised) signal after variance stabilization.
    sigma : float or array_like
        Standard deviation of the Gaussian noise component (before VST).
    alpha : float, optional
        Positive scaling factor of the Poisson component (default = 1).
    g: float, optional
        Mean of the Gaussian noise component (default = 0).

    Returns
    -------
    exact_inverse : ndarray
        Approximation of the exact unbiased inverse.
    """

    D = np.asarray(D, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    # Handle alpha scaling (same logic as MATLAB code)
    if alpha is not None:
        sigma = sigma / alpha

    # Closed-form approximation
    exact_inverse = (
        (D / 2.0) ** 2
        + (1.0 / 4.0) * np.sqrt(3.0 / 2.0) * D ** (-1)
        - (11.0 / 8.0) * D ** (-2)
        + (5.0 / 8.0) * np.sqrt(3.0 / 2.0) * D ** (-3)
        - 1.0 / 8.0
        - sigma ** 2
    )

    # Enforce non-negativity
    exact_inverse = np.maximum(0.0, exact_inverse)

    # Reverse the initial variable change
    if alpha is not None:
        exact_inverse = exact_inverse * alpha

    if g is not None:
        exact_inverse = exact_inverse + g

    return exact_inverse

def DoseRestorationSCUNet(img,CNN,device, xi_q, reducFactor, Tau, xi_e):
    """
    Restoration of low-dose DBT projections
    Based on:
    Borges, Lucas R., et al. "Restoration of low-dose digital breast tomosynthesis."
    Measurement Science and Technology 29.6 (2018): 064003.

    Parameters
    ----------
    img : ndarray
        Original image with standard dose (RAW DBT projection or RAW FFDM)
    xi_q : float
        Gain of the quantum noise
    reducFactor : float
        Dose reduction rate (e.g. 0.5 for 50% reduction)
    Tau : float
        Detector offset
    xi_e : float
        Standard deviation of electronic noise

    Returns
    -------
    imgRest : ndarray
        Restored image
    imgDenoised : ndarray
        Denoised image
    """

    img = np.asarray(img, dtype=float)

    # -------------------------------------------------
    # Apply Generalized Anscombe Transform (GAT)
    # -------------------------------------------------
    fz = (2.0 / xi_q) * np.sqrt(
        np.maximum(
            0.0,
            xi_q * (img - Tau) + (3.0 / 8.0) * xi_q ** 2 + xi_e ** 2
        )
    )

    # -------------------------------------------------
    # Normalization
    # -------------------------------------------------
    m = fz.min()
    M = fz.max()
    fz_norm = (fz - m) / (M - m)

    # -------------------------------------------------
    # Denoising using SCUNet
    # -------------------------------------------------
    sigma = 1.0 / (M - m)
    
    img_norm_tensor = torch.from_numpy(fz_norm).float()
    img_norm_tensor = img_norm_tensor.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    img_norm_tensor = img_norm_tensor.repeat(1, 3, 1, 1)         # (1,3,H,W)
    img_norm_tensor = img_norm_tensor.to(device)
    
    start = time.perf_counter()
    with torch.inference_mode():
        tensor_denoised_SCUNet = CNN(img_norm_tensor,sigma = sigma)
    end = time.perf_counter()
    inference_time = (end - start)

    tensor_denoised_SCUNet = tensor_denoised_SCUNet.mean(dim=1, keepdim=True)   # (B, 1, H, W)
    D_norm = (tensor_denoised_SCUNet.squeeze(0).squeeze(0).detach().cpu().numpy())

    D = D_norm * (M - m) + m

    # -------------------------------------------------
    # Inverse Generalized Anscombe Transform
    # -------------------------------------------------
    yhat_cfa = GenAnscombe_inverse_closed_form(
        D,
        sigma=xi_e,
        alpha=xi_q,
        g=0
    )

    imgDenoised = yhat_cfa + Tau

    # -------------------------------------------------
    # Weighted sum of reduced image and denoised image
    # -------------------------------------------------
    yhat = (imgDenoised - Tau) / reducFactor

    omega1 = np.sqrt(
        (xi_q * yhat + xi_e ** 2) /
        (reducFactor * xi_q * yhat + xi_e ** 2)
    )

    omega2 = (1.0 / reducFactor) - omega1

    imgRest = (
        omega1 * (img - Tau)
        + omega2 * (imgDenoised - Tau)
        + Tau
    )

    return imgRest, imgDenoised,inference_time

Noise_Parameters = loadmat("hologic-noise-parameters/Noise_Parameters_Hologic_DM.mat") #Getting the noise parameters from the true equipment

#factors = [1, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.6, 0.55, 0.50]
#factors = [100, 95, 90, 85, 80, 75, 70, 65, 60, 55, 50]
factors = [100, 50, 25]
ke = 1
xi_s = 0
xi_e = Noise_Parameters['xi_e'][0][0]
Tau = Noise_Parameters['Tau'][0][0]
xi_q = Noise_Parameters['xi_qi']
xi_q = xi_q[:, ::-1]


################-------------SCUNet-------------####################
device = 'cuda' if torch.cuda.is_available() else 'cpu'
SCUNet = dinv.models.SCUNet(in_nc=3, pretrained='download')
SCUNet = SCUNet.to(device).eval()
inference_time_SCUNet = []

for j in range(0,100):
    for i in range(0,5):
        for factor in factors:
            ROI_xi_q = np.load(f"vct-denoising/ROI_{j}_roi_xi_q.npy")
            img = np.load(f"vct-denoising/ROI_{j}_PG_{factor}dose_rlz{i}.npy")
            img_restored_SCUNet,img_denoised_SCUNet, inference_time = DoseRestorationSCUNet(img,SCUNet,device,ROI_xi_q,(factor/100),Tau,xi_e)
            img_denoised_SCUNet = img_denoised_SCUNet.astype(np.uint16, copy=False)
            inference_time_SCUNet.append(inference_time)
            np.save(f"OutputDenoisePGPipelineSCUNET/ROI_{j}_PG_{factor}_dose_denoised_pipeline_scunet_rlz{i}.npy", img_denoised_SCUNet)
        progress = (i + 1) / 100
        filled = int(40 * progress)
        bar = "█" * filled + "-" * (40 - filled)
        print(f"\rProgresso: |{bar}| {progress*100:6.2f}% ({i+1}/{100})",
                  end="", flush=True)

media_SCUNet = np.mean(inference_time_SCUNet)
desvio_pop_SCUNet = np.std(inference_time_SCUNet)# populacional

print(f"Tempo de execução média: {media_SCUNet:.6f} segundos")
print(f"Tempo de execução devio populacional: {desvio_pop_SCUNet:.6f} segundos")

for j in range(0,100):
    for i in range(0,5):
        for factor in factors:
            ROI_xi_q = np.load(f"vct-denoising/ROI_{j}_roi_xi_q.npy")
            img = np.load(f"vct-denoising/ROI_{j}_smc_PG_{factor}dose_rlz{i}.npy")
            img_restored_SCUNet,img_denoised_SCUNet, inference_time = DoseRestorationSCUNet(img,SCUNet,device,ROI_xi_q,(factor/100),Tau,xi_e)
            img_denoised_SCUNet = img_denoised_SCUNet.astype(np.uint16, copy=False)
            inference_time_SCUNet.append(inference_time)
            np.save(f"OutputDenoisePGPipelineSCUNET/ROI_{j}_smc_PG_{factor}_dose_denoised_pipeline_scunet_rlz{i}.npy", img_denoised_SCUNet)
        progress = (i + 1) / 100
        filled = int(40 * progress)
        bar = "█" * filled + "-" * (40 - filled)
        print(f"\rProgresso: |{bar}| {progress*100:6.2f}% ({i+1}/{100})",
                  end="", flush=True)

media_SCUNet = np.mean(inference_time_SCUNet)
desvio_pop_SCUNet = np.std(inference_time_SCUNet)# populacional

print(f"Tempo de execução média: {media_SCUNet:.6f} segundos")
print(f"Tempo de execução devio populacional: {desvio_pop_SCUNet:.6f} segundos")



