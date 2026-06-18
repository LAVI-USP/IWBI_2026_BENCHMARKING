# Benchmarking Pretrained Machine Learning Denoisers for Low-Dose Digital Mammography: The Impact of Physics-Guided Model-Based Integration

<p align="center">
  <img src="figures/poster.png" width="900">
</p>

<p align="center">
<b>Official repository of the paper presented at IWBI 2026.</b>
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange.svg)
![Kaggle](https://img.shields.io/badge/Kaggle-Available-20BEFF.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

</p>

---

## 📖 Overview

This repository contains the official implementation of the paper:

> **Benchmarking Pretrained Machine Learning Denoisers for Low-Dose Digital Mammography: The Impact of Physics-Guided Model-Based Integration**

Low-dose digital mammography is an attractive strategy to reduce radiation exposure, but it increases image noise and may impair lesion detectability. This work evaluates several pretrained deep learning denoisers and investigates whether a **physics-guided model-based deep learning (MBDL) framework**, based on variance stabilization, can improve denoising performance and preserve clinically relevant image structures.

---

## 🧠 Included Denoisers

The repository provides Python implementations (`.py`) for image denoising using the following pretrained architectures:

| Model | Category |
|-------|----------|
| DRUNet | CNN |
| DnCNN | CNN |
| SCUNet | CNN |
| DSCp | CNN |
| GSDRUNet | CNN |
| Restormer | Hybrid |
| SwinIR | Hybrid |

Each denoiser is available as an independent **`.py` script** for inference and evaluation.

---

## 🔬 Physics-Guided Pipeline

The implemented pipeline follows:

```text
Noisy Image
      ↓
Variance Stabilization Transform (VST)
      ↓
Pretrained Deep Learning Denoiser
      ↓
Inverse VST
      ↓
Denoised Image
```

The repository includes all necessary code to reproduce this physics-guided denoising framework.

---

## 📂 Repository Structure

```text
├── denoisers/
│   ├── drunet.py
│   ├── dncnn.py
│   ├── scunet.py
│   ├── dscp.py
│   ├── gsdrunet.py
│   ├── restormer.py
│   └── swinir.py
│
├── model_observer/
│   └── model_observer.py
│
├── notebooks/
│   ├── noise_insertion.ipynb
│   ├── metrics_and_statistics.ipynb
│   ├── model_observer_results.ipynb
│   └── ...
│
└── README.md
```

---

## 📊 Jupyter Notebooks

The repository also contains several **Jupyter notebooks (`.ipynb`)** dedicated to:

- Noise insertion and realistic mammographic noise simulation;
- Objective image quality metrics;
- Statistical tests;
- Model Observer experiments;
- ROC analysis and microcalcification detectability.

---

## 🌐 Kaggle Notebooks

The notebooks are also publicly available on Kaggle:

### Noise Insertion

🔗 https://www.kaggle.com/code/dyegoalvesp/iwbi-2026-noise-insertion

---

### Noise Insertion for Model Observer Experiments

🔗 https://www.kaggle.com/code/dyegoalvesp/iwbi-2026-noise-insertion-v2

---

### Objective Metrics and Statistical Analysis

🔗 https://www.kaggle.com/code/dyegoalvesp/iwbi-2026-metrics-and-results-pg-pipeline

---

### Model Observer Results

🔗 https://www.kaggle.com/code/dyegoalvesp/results-model-observer

---

## 📈 Evaluation

The denoisers are evaluated using both objective image quality metrics and observer performance analysis.

### Objective Metrics

- PSNR
- SSIM
- HaarPSI
- MSE
- Bias²
- Residual Noise

### Model Observer

- Channelized Hotelling Observer (CHO)
- Microcalcification Detection Task
- ROC Analysis
- AUC Comparison

---

## ⚙️ Main Features

✔ Pretrained deep learning denoisers

✔ Physics-guided variance stabilization framework

✔ Mammographic noise insertion pipeline

✔ Objective image quality assessment

✔ Statistical significance tests

✔ Channelized Hotelling Observer implementation

✔ ROC and AUC analysis

✔ Reproducible Jupyter notebooks

---

## 📚 Citation

If you use this repository in your research, please cite:

```bibtex
@article{pereira2026benchmarking,
  title={Benchmarking Pretrained Machine Learning Denoisers for Low-Dose Digital Mammography: The Impact of Physics-Guided Model-Based Integration},
  author={Pereira, Dyego A. and Brandão, Renann F. and Borges, Lucas R. and Barufaldi, Bruno and Maidment, Andrew D. A. and Vieira, Marcelo A. C.},
  journal={IWBI 2026},
  year={2026}
}
```

---

## 👥 Authors

- **Dyego A. Pereira**
- Renann F. Brandão
- Lucas R. Borges
- Bruno Barufaldi
- Andrew D. A. Maidment
- Marcelo A. C. Vieira

---

<p align="center">
Developed for research in <b>Low-Dose Digital Mammography</b>, <b>Deep Learning Denoising</b>, and <b>Model Observer Analysis</b>.
</p>
