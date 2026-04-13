# 🦴 Bone Fracture Detection from X-Ray Images

A deep learning pipeline for classifying bone fractures from radiographic X-ray images using a custom CNN architecture, built to support medical professionals in the diagnostic process.

---

## 📌 Project Overview

Identifying bone fractures from X-ray images is a critical and time-sensitive task in emergency medical care. Missed or delayed diagnoses can lead to improper treatment and longer recovery times. This project builds a deep learning model that classifies X-ray images as either **fractured** or **not fractured**, with the goal of serving as a decision-support tool for radiologists and medical personnel.

The system could help hospitals by:
- Acting as a real-time second opinion for radiologists
- Prioritizing urgent fracture cases in busy emergency departments
- Reducing diagnostic errors and workload
- Improving patient outcomes through faster triage

---

## Repository Structure

```
bone-fracture-xray-detection/
├── README.md
├── Team_38_Project_Code.ipynb      # Full pipeline: preprocessing, training, evaluation
├── Team_38_Project_Report.pdf      # Final project report
└── data/                           # Dataset (download from Kaggle - link below)
    ├── train/
    │   ├── fractured/
    │   └── not fractured/
    ├── val/
    │   ├── fractured/
    │   └── not fractured/
    └── test/
        ├── fractured/
        └── not fractured/
```

---

## Dataset

- **Source:** [Fracture Multi-Region X-ray Dataset — Kaggle](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data)
- **Total Images:** 10,581 radiographic X-ray images
- **Splits:** Train (9,246) · Validation (829) · Test (506)
- **Classes:** `fractured` / `not fractured`
- **Body Regions:** Hand, wrist, elbow, hip, knee, and more

---

## Data Preprocessing

| Step | Details |
|------|---------|
| Grayscale Conversion | X-rays contain only intensity info — converted to single channel |
| Resizing | 256×256 (training), 224×224 (evaluation) |
| Augmentation | Random crops, ±10° rotations, horizontal flips |
| Normalization | Mean & std computed from training set; applied consistently across all splits |
| Integrity Check | All 10,581 images scanned for corruption, zero-byte files, and unsupported formats |

---

## Models

### Baseline: VGG16 (Transfer Learning)
- Pretrained on ImageNet; final classifier replaced with 2-unit output
- All convolutional layers frozen; only classifier layers trained
- **Test Accuracy: 72.7%** · Test Loss: 0.5283
- Limitation: Heavy architecture not optimized for medical grayscale imagery

### Final Model: Custom 3-Layer CNN 
A lightweight, domain-specific CNN built for radiographic classification:

| Layer | Details |
|-------|---------|
| Block 1 | Conv2d(1→16), ReLU, MaxPool(2×2) — low-level edges & intensity gradients |
| Block 2 | Conv2d(16→32), ReLU, MaxPool(2×2) — bone contours & structural boundaries |
| Block 3 | Conv2d(32→64), ReLU, MaxPool(2×2) — high-level fracture patterns |
| FC Layer | 512 units — abstract non-linear decision boundaries |
| Dropout | p=0.25 — regularization against overfitting |
| Output | 2 units (fractured / not fractured) |

- **Optimizer:** Adam (lr=1e-3, weight decay=1e-5)
- **Loss:** CrossEntropyLoss
- **Best Checkpoint:** Epoch 18 (lowest validation loss)

---

## Results

| Metric | VGG16 Baseline | Custom CNN |
|--------|---------------|------------|
| Test Accuracy | 72.7% | **99%** |
| Test Loss | 0.5283 | **0.0189** |
| Sensitivity | — | **98%** |
| Specificity | — | **100%** |
| False Negatives | — | 4 out of 238 |
| False Positives | — | 0 out of 268 |

The model correctly identified 234 out of 238 fractured cases and all 268 non-fractured cases — no false alarms to clinicians, and near-perfect sensitivity for catching real fractures.

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/bone-fracture-xray-detection.git
   cd bone-fracture-xray-detection
   ```

2. Install dependencies:
   ```bash
   pip install torch torchvision matplotlib scikit-learn numpy pillow
   ```

3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data) and place it in the `data/` folder following the structure above.

4. Open and run the notebook:
   ```bash
   jupyter notebook Team_38_Project_Code.ipynb
   ```

---

## Business Impact

A 99% accurate, lightweight fracture detection model has meaningful real-world applications:

- **Reduce radiologist workload** by automatically filtering clearly normal images
- **Speed up triage** — flagging suspected fractures for priority review
- **Improve outcomes** through earlier intervention in emergency settings
- **Lower costs** by automating first-pass image assessment
- **Scalable** — lightweight enough to integrate into existing hospital imaging systems

---

## Ethical Considerations

This model is designed to **assist**, not replace, medical professionals. Doctors must retain final decision-making authority. The system should be continuously monitored for performance drift across different hospitals and imaging equipment, and all patient data must be handled in compliance with healthcare privacy regulations (HIPAA, etc.).

---

## License

This project was completed as part of an academic course. Dataset sourced from Kaggle under its respective license.
