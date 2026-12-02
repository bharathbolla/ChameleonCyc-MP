<div align="center">

# ChameleonCyc-MP: Disentangling Stereochemistry, Foundation-Model Scaling, and Mechanistic Interpretability in Cyclic Peptide Membrane Permeability Prediction

**Bharath Kumar Bolla** (Novartis, Hyderabad, India) & **Raghavender Surya Upadhyayula** (Amgen, Hyderabad, India)

**100% open-source benchmarking, chiral 2D vs. PLM scaling audits, inside-fold Top-K Sparse Autoencoders + Exact TreeSHAP, DoWhy/EconML structural causal validation, explicit-solvent 4D-Plus MD mining, and an interactive medicinal-chemistry web platform (`ChameleonCyc-Explorer v3`).**

[![Live Web App](https://img.shields.io/badge/Live_App-ChameleonCyc--Explorer_v3-003366?style=for-the-badge&logo=streamlit&logoColor=white)](https://chameleoncyc-explorer-189627569441.us-central1.run.app/)
[![Benchmark](https://img.shields.io/badge/CycPeptMPDB-6%2C889_PAMPA_%2B_5%2C135_4D--MD-0F766E?style=for-the-badge)](results/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](environment_lock.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

</div>

<p align="center">
  <img src="figures/Fig1_JCIM_Master_Architecture.png" width="95%" alt="ChameleonCyc-MP End-to-End Architecture and Mechanistic Interpretability Workflow"/>
</p>
<p align="center">
  <em><b>Figure 1. End-to-End Open-Source Architecture.</b> Leak-free four-regime evaluation (R1–R4), ring-invariant ChameleonCyc-MP with Tobit censoring and split-conformal calibration, frozen foundation-model probing &amp; ESM-2 scaling audit, and inside-fold Top-K Sparse Autoencoder (SAE) disentanglement with Exact TreeSHAP attribution.</em>
</p>

---

## Core Scientific Findings

| Benchmark / Discovery | Key Quantitative Finding | Source Script & JSON |
| :--- | :--- | :--- |
| **1. Stereochemical Dominance** | `65.9%` (`4,539 / 6,889`) of CycPeptMPDB entries are D/L stereoisomeric variants. Open-source chiral 2D fingerprints alone outperform commercial-MOE CycPeptMP (**10-fold R² = 0.69 vs. 0.61**; D/L cliff accuracy **80.2% vs. 18.0%** R1 / **0.01%** R2) and generalize across cellular **Caco-2** and **RRCK** assays (`p <= 0.045`). | [`src/e2_refine_r2_and_baselines.py`](src/e2_refine_r2_and_baselines.py)<br>[`src/run_rev1_cell_assay_transfer.py`](src/run_rev1_cell_assay_transfer.py) |
| **2. Inverse PLM Scaling & Chirality Blind Spot** | Scaling ESM-2 `18.5x` (`35M -> 150M -> 650M`) does **not** fix D/L stereochemistry blindness (`R² = 0.376 -> 0.385`), and compact **ESM-2 35M** achieves the strongest novel-scaffold generalization (**R2 R² = 0.4195** vs. `0.3945` for 150M and `0.3943` for 650M), while Level-2 meta-stacking reaches **10-fold R² = 0.7045** (MLP) / **MAE = 0.2981** (Huber). | [`src/e5b_plm_scaling_chirality_audit.py`](src/e5b_plm_scaling_chirality_audit.py)<br>[`src/e5_agent3_meta_stacking.py`](src/e5_agent3_meta_stacking.py) |
| **3. Top-K SAE vs. Dense Split Hijacking** | Inside-fold Dense PCA-32 hijacks **19–23%** of GBDT splits and degrades generalization, whereas strictly inside-fold **Top-K SAE (`1,248 -> 2,048, K = 32`)** takes a surgical **5.2–6.1%** TreeSHAP share and uniquely improves cross-laboratory R3 transfer (`p = 0.002`). | [`src/e5_agent4_sae_mech_interp.py`](src/e5_agent4_sae_mech_interp.py)<br>[`src/e5_sae_shap_analysis.py`](src/e5_sae_shap_analysis.py) |
| **4. Observational Causal Validation** | DoWhy backdoor (3/3 refutations passed; null placebo) and EconML LinearDML confirm a positive treatment effect for acyclic N-methylation (**+0.06 to +0.25 logP**, corroborated by **+0.144 logP** across `1,652` natural same-lab pairs) and an incremental causal effect for the 59-switch `S_NMe` SAE bundle (**+0.124 logP, p = 0.0255**), while the 33-switch `S_DL` bundle is causally null (`p = 0.998`). | [`src/run_e6_structural_causal_validation.py`](src/run_e6_structural_causal_validation.py)<br>[`src/run_e6_bundled_sae_causal_validation.py`](src/run_e6_bundled_sae_causal_validation.py) |
| **5. Calibration, Lab Anchoring & 4D-Plus MD** | Localized Tanimoto kernel-weighted conformal calibration restores **~90% coverage** across R1–R3 (`89.9% / 89.4% / 90.8%`); **3–5 local anchor peptides** flip external-lab R3 `R²` from `-0.132` to `+0.187` (`+0.249` at `k = 10`); and explicit-solvent **4D-Plus MD** (`1.032M` Water/Hexane frames) selectively improves novel-scaffold OOD (`p = 0.003`). | [`src/run_rev2_fewshot_and_nonlinear.py`](src/run_rev2_fewshot_and_nonlinear.py)<br>[`src/run_rev3_conformal_tobit_steering.py`](src/run_rev3_conformal_tobit_steering.py)<br>[`src/run_4d_plus_r1_r2_r3_benchmark.py`](src/run_4d_plus_r1_r2_r3_benchmark.py) |

---

## Repository Structure

```text
chameleoncyc-mp/
├── src/                        # 18 leak-free, reproducible experiment scripts (E1-E6, Rev1-Rev3, 4D-Plus)
├── scripts/figures/            # 300-DPI publication figure generation scripts
├── figures/                    # High-resolution 300-DPI manuscript & TOC graphics
├── app/                        # Deployed ChameleonCyc-Explorer v3 Streamlit web app + Dockerfile
├── results/                    # 16 verified JSON benchmark artifacts backing all manuscript tables & figures
├── data/                       # Dataset setup instructions (CycPeptMPDB)
├── environment_lock.txt        # Exact pinned Python environment (123 packages)
└── LICENSE                     # MIT License
```

---

## Step-by-Step Reproduction Guide

### 1. Environment & Data Setup
```bash
git clone https://github.com/bharathbolla/chameleoncyc-mp.git
cd chameleoncyc-mp
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r environment_lock.txt
```
Download `CycPeptMPDB_Peptide_All.csv` from [CycPeptMPDB](https://cycpeptmpdb.com/) and place it in `data/CycPeptMPDB_Peptide_All.csv`.

### 2. Run the Complete Benchmark, Interpretability & Causal Pipeline
```bash
# Stage 1: Data hygiene audit & deterministic R1-R4 splits
python src/e1_hygiene_splits.py

# Stage 2: Open-source chiral 2D baselines & Proline-rejecting N-Me SMARTS
python src/e2_refine_r2_and_baselines.py

# Stage 3: Dual-solvent local 3D conformer negative control & ChameleonCyc-MP neural model
python src/e3_dual_solvent_chameleon.py
python src/e4_chameleoncyc_mp.py

# Stage 4: Frozen ChemBERTa/ESM-2 probing, PLM scaling, inside-fold Top-K SAE & Exact TreeSHAP
python src/e5_extract_embeddings.py
python src/e5_agent1_early_fusion.py
python src/e5_agent2_neural_fusion.py
python src/e5_agent3_meta_stacking.py
python src/e5_agent4_sae_mech_interp.py
python src/e5_sae_shap_analysis.py
python src/e5b_plm_scaling_chirality_audit.py

# Stage 5: DoWhy/EconML structural & bundled-SAE causal validation
python src/run_e6_structural_causal_validation.py
python src/run_e6_bundled_sae_causal_validation.py

# Stage 6: Cellular transfer (Caco-2/RRCK/MDCK), few-shot R3, adaptive conformal, Tobit, SAE steering & 4D-Plus MD
python src/run_rev1_cell_assay_transfer.py
python src/run_rev2_fewshot_and_nonlinear.py
python src/run_rev3_conformal_tobit_steering.py
python src/run_4d_plus_r1_r2_r3_benchmark.py
```

### 3. Launch `ChameleonCyc-Explorer v3` Locally (or via Docker)
```bash
# Build local inference bundles (optional if using prebuilt bundles)
python app/build_explorer_bundle.py

# Run Streamlit locally
streamlit run app/chameleoncyc_explorer.py --server.port=7860

# Or build & run the production container
docker build -t chameleoncyc-explorer ./app
docker run -p 7860:7860 chameleoncyc-explorer
```
Or explore the live deployed app directly at: **[https://chameleoncyc-explorer-189627569441.us-central1.run.app/](https://chameleoncyc-explorer-189627569441.us-central1.run.app/)**

---

## Citation

```bibtex
@article{bolla2026chameleoncyc,
  title   = {Disentangling Stereochemistry, Foundation-Model Scaling, and Mechanistic Interpretability in Cyclic Peptide Membrane Permeability Prediction},
  author  = {Bolla, Bharath Kumar and Upadhyayula, Raghavender Surya},
  journal = {Journal of Chemical Information and Modeling},
  year    = {2026},
  note    = {Submitted; code and web platform available at https://github.com/bharathbolla/chameleoncyc-mp}
}
```

## License
Released under the [MIT License](LICENSE).
