---
title: ChameleonCyc-Explorer
emoji: 🧬
colorFrom: teal
colorTo: blue
sdk: streamlit
sdk_version: 1.41.0
app_file: chameleoncyc_explorer.py
pinned: false
license: mit
---

# 🧬 ChameleonCyc-Explorer

Interactive open-source companion web application for **Cyclic Peptide Membrane Permeability Prediction, Exact TreeSHAP Interpretability, Live 2D Molecular Editing, and Structural Causal Validation (DoWhy + EconML)**.

## Key Features
- **Live 2D Molecular Editor:** Cap exposed amide `NH` donors to acyclic `N-Methyl` groups, demethylate `N-Me` shields, or invert individual 3D stereocenters `(S) ↔ (R)` and watch the 2D macrocycle structure, predicted PAMPA logP, 90% split-conformal interval, and Exact TreeSHAP update in real time.
- **Exact TreeSHAP Attribution:** Filterable by *All Features*, *2D Chemical Descriptors*, *Top-K SAE Language-Model Switches*, and *Chiral Morgan Fingerprint Bits*, plus a **Side-by-Side Activity Cliff $\Delta$-TreeSHAP Comparator**.
- **Structural Causal Validation (`DoWhy` + `EconML CausalForestDML`):** Live peptide-specific heterogeneous treatment effects ($\hat{\tau}(x) \pm 95\%$ CI) for `+1 Acyclic N-Me` and `+1 Exposed Amide NH`, backed by DoWhy Placebo, Subset, and Random Common Cause refutation tests.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run chameleoncyc_explorer.py
```
