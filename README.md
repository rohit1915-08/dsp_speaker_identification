# Sentinel AI: Robust Speaker Identification via DSP

**A Zero-Cloud, Privacy-First Meeting Intelligence Platform**

---

### 🚀 Overview

Sentinel AI is a specialized Digital Signal Processing (DSP) system designed to identify speakers in a multi-person environment without relying on cloud-based biometrics. By extracting unique **Acoustic Fingerprints** (MFCCs) and applying **Statistical Pattern Matching**, the system diarizes meetings—labeling "who said what" locally and securely on the edge.

### 🛠️ Core Engineering Principles (ECE Focus)

This project is built on fundamental Signal Processing theories rather than high-level "black-box" libraries:

- **Z-Domain Filtering:** Implementation of a first-order FIR Pre-emphasis filter ($H(z) = 1 - 0.97z^{-1}$) to balance the spectral tilt of human speech.
- **Stationary Analysis:** Utilizing 25ms Hamming Windows to satisfy the quasi-stationary assumption of speech signals, preventing spectral leakage.
- **Psychoacoustics:** Implementation of a non-linear Mel-Filterbank to simulate the human ear’s logarithmic frequency perception.
- **Feature Decorrelation:** Using Discrete Cosine Transform (DCT) to extract the first 13 Mel-Frequency Cepstral Coefficients (MFCCs), representing the physical dimensions of the speaker's vocal tract.

---

### 📂 Project Structure

```text
Sentinel-DSP/
├── app.py              # Streamlit Web UI & System Orchestration
├── dsp_engine.py       # The Mathematical Heart (Filters, FFT, MFCC, Similarity)
├── speaker_db.json     # Local Biometric Registry (Voice Prints)
└── README.md           # Project Documentation
```
