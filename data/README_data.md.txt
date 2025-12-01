# Data Availability and Usage Guide

This folder contains documentation for the datasets used in:

> Ko, C. (2025).  
> *Kernel Principal Component Analysis for Uncertain Data Objects and its Application in Classification*.  
> Applied Stochastic Models in Business and Industry.

Because the real datasets used in the paper are subject to licensing or redistribution restrictions, **no raw real data files are included in this repository**.  
This document explains:

1. The types of data used in the paper  
2. Which datasets are available here  
3. How to obtain the real datasets  
4. How to use your own datasets with the provided MATLAB scripts

---

## 1. Synthetic Data (Included via Scripts)

The simulation studies in the paper use **synthetic uncertain data**, generated directly inside the MATLAB scripts located in:
experiments/synthetic/


These scripts generate:
- class means  
- covariance matrices  
- samples for each uncertain object  
- kernel matrices  
- classification results  

No external data files are required for the synthetic experiments.

---

## 2. Real Datasets (Not Included)

The repository includes **all scripts** needed to run the real-data experiments, but **not** the actual datasets. This is due to:

- third-party licensing restrictions,  
- ethical/legal limitations, or  
- dataset usage agreements.

The real datasets used in the paper fall into two categories:

### **(A) EEG Datasets**
Used in:

- `UKPCA_RealData_EEG.m`
- `UKPCA_RealData_EEG_CrossValidation.m`

These datasets originate from the **BCI Competition** (e.g., BCI Competition IV).  
They must be obtained directly from the official source:

👉 https://www.bbci.de/competition/

Users must follow the competition’s terms of use.

### **(B) Excel / Multidimensional Real Data**

Scripts such as:

- `RealData_Complete_2Classes_mulitdim_RBFkernel.m`
- `UKPCA_RealData.m`

expect an Excel file where:
- columns **1 to (n−1)** contain features  
- column **n** contains the class label  

Example expected format:

| Feature 1 | Feature 2 | … | Feature d | Class |
|-----------|-----------|----|------------|-------|
| value     | value     | … | value      | 1     |
| value     | value     | … | value      | 2     |

If your dataset follows this structure, you can plug it directly into the scripts.

---

## 3. How to Obtain the Real Data

### **EEG Data**
Download from the BCI Competition website under their license.

### **Other Real Data**
If your real data:
- came from a source requiring permission,
- was provided privately,
- or should not be redistributed,

then you must obtain it from the original provider.

If your dataset *is proprietary or restricted*, consider:

- **creating a public anonymized subset**,  
- or  
- **providing synthetic data with the same dimensional structure**.

Both approaches will allow others to run your scripts.

---

## 4. Using Your Own Real Data With These Scripts

To apply UKPCA to your own dataset:

### **Step 1 — Prepare Your Data**
Format your real dataset such that:
- Each row = an object  
- Each column = a feature (except final label column)  
- Last column = class label (if performing classification)

Example for MATLAB:

```matlab
data = xlsread('mydata.xlsx');
X = data(:, 1:end-1);   % features
y = data(:, end);       % labels


Step 2 — Place Your File in This Folder

Place your dataset inside the data/ folder, for example:

data/my_realdata.xlsx

Step 3 — Update the Script

Modify the xlsread or load line in the real-data scripts:

data = xlsread('../data/my_realdata.xlsx');

Step 4 — Run the Script

For example:

cd('experiments/real');
UKPCA_RealData


This will:

construct uncertain objects

compute kernel matrices

apply UKPCA

run classification (if labels exist)

5. Synthetic Demonstration in Place of Real Data

If the original real datasets are unavailable, users may still reproduce the pipeline by:

running the synthetic scripts in experiments/synthetic/, or

generating synthetic data with the same dimensional structure as their real dataset.

Example:

n = 120;   % number of objects
d = 15;    % dimensionality

mu = randn(n, d);
Sigma = eye(d);

% simulate uncertain objects
X = mvnrnd(mu, Sigma);


This allows end-to-end testing of UKPCA without requiring restricted datasets.

6. Summary

Synthetic data → generated automatically by included scripts

Real datasets → not distributed here due to licensing restrictions

Instructions → provided to substitute your own real data or obtain the originals

All code → available to reproduce the full methodology

For any additional details, refer to the main README.md or contact the corresponding author of the paper.
