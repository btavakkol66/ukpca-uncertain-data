# Kernel Principal Component Analysis for Uncertain Data Objects

This repository contains the MATLAB code used in the paper:

> Ko, C. (2025).  
> **Kernel Principal Component Analysis for Uncertain Data Objects and its Application in Classification**.  
> *Applied Stochastic Models in Business and Industry*, Special Issue on Explainable Data Science Techniques.

The repository provides:

- The implementation of the proposed kernel PCA method for uncertain data objects.
- Scripts for the synthetic simulations and classification experiments.
- Scripts used for the real-data applications (EEG / other real datasets).
- Instructions to reproduce the numerical results in the paper (up to the limitations of data licensing).

---

## Repository structure

```text
ukpca-uncertain-data/
├─ README.md
├─ src/                    # Core methods and helper functions
├─ experiments/
│  ├─ synthetic/           # Synthetic simulations and classification experiments
│  └─ real/                # Real-data application scripts (require external datasets)
├─ data/                   # Information about datasets (no restricted data included)

