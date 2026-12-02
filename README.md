<div align="center">

# ChameleonCyc-MP: Disentangling Stereochemistry, Foundation-Model Scaling, and Mechanistic Interpretability in Cyclic Peptide Membrane Permeability Prediction

**Bharath Kumar Bolla** (Novartis, Hyderabad, India) & **Raghavender Surya Upadhyayula** (Amgen, Hyderabad, India)

**100% open-source benchmarking across 6,889 audited macrocycles, stereochemical activity-cliff dissection, ESM-2 inverse-scaling audit, inside-fold Top-K Sparse Autoencoders + Exact TreeSHAP, DoWhy/EconML structural causal validation, explicit-solvent 4D-Plus MD (1.032M frames), and an interactive medicinal-chemistry web platform (`ChameleonCyc-Explorer v3`).**

[![Manuscript v11](https://img.shields.io/badge/Manuscript-v11_DOCX-0F2942?style=for-the-badge)](paper/ChameleonCyc_MP_Manuscript_v11.docx)
[![Supporting Info](https://img.shields.io/badge/Supplement-Tables_S1--S11_+_Figs_S1--S12-047857?style=for-the-badge)](paper/ChameleonCyc_MP_Supporting_Information_v11.docx)
[![Live Web App](https://img.shields.io/badge/Live_App-ChameleonCyc--Explorer_v3-003366?style=for-the-badge&logo=streamlit&logoColor=white)](https://chameleoncyc-explorer-189627569441.us-central1.run.app/)
[![CycPeptMPDB](https://img.shields.io/badge/Dataset-6%2C889_PAMPA_%2B_5%2C135_4D--MD-0F766E?style=for-the-badge)](results/)
[![Cellular Assays](https://img.shields.io/badge/Cell_Transfer-Caco--2_%7C_RRCK_%7C_MDCK-7C3AED?style=for-the-badge)](src/run_rev1_cell_assay_transfer.py)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](environment_lock.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

</div>

<p align="center">
  <img src="figures/Fig1_JCIM_Master_Architecture.png" width="96%" alt="ChameleonCyc-MP End-to-End Architecture and Mechanistic Interpretability Pipeline"/>
</p>
<p align="center">
  <em><b>Figure 1. End-to-End Open-Source Architecture.</b> Leak-free four-regime evaluation (R1–R4), ring-invariant ChameleonCyc-MP with Tobit left-censoring and split-conformal calibration, frozen foundation-model probing &amp; ESM-2 scaling audit, and inside-fold Top-K Sparse Autoencoder (SAE) disentanglement with Exact TreeSHAP attribution.</em>
</p>

---

## Why This Study?

Macrocyclic peptides occupy a premier Beyond-Rule-of-5 (bRo5) therapeutic modality capable of engaging flat protein–protein interaction surfaces, yet designing orally bioavailable macrocycles remains difficult because passive membrane permeability depends delicately on **D/L stereochemistry**, **backbone N-methylation shielding**, **chameleonic intramolecular hydrogen-bond (IMHB) switching**, and **inter-laboratory assay shifts**.

Existing permeability predictors often rely on proprietary commercial descriptors (e.g., MOE), optimistic random splits, and opaque foundation-model embeddings that fail silently out-of-distribution. **ChameleonCyc-MP** resolves these gaps through a fully open-source, leak-free framework audited across **four progressively harder generalization regimes**:
- **Regime R1 (In-Series ID):** 10-fold CV + Kennard–Stone holdout + held-out calibration partition (`val_cal`).
- **Regime R2 (Novel-Scaffold OOD):** 5-fold balanced hierarchical scaffold clustering (108 chemical families).
- **Regime R3 (External-Laboratory OOD):** 5-fold Leave-One-Source-Out across 35 literature sources.
- **Regime R4 (Single-Edit Activity & Stereoisomer Cliffs):** 2,850,764 same-source matched molecular pairs (`707,846` cliffs `|ΔlogP| >= 1.0`, `11,222` exact D/L epimer cliffs).

---

## Visual Walkthrough of Core Scientific Findings

### 1. Stereochemistry Dominates CycPeptMPDB — and Open-Source Chiral 2D Beats Commercial MOE
A pre-flight forensic hygiene audit of `6,889` unique canonical PAMPA peptides revealed that **65.9% (`4,539 / 6,889`) are D/L stereoisomeric variants** collapsing onto just `2,350` unique 2D connectivity graphs. A single `(S) -> (R)` stereocenter flip can trigger a **66-fold** permeability jump on an identical 2D graph, while backbone N-methylation shielding drives **>300-fold** gains.

<p align="center">
  <img src="figures/Fig2_Macrocycle_Structures_Cliffs.png" width="90%" alt="Real CycPeptMPDB Macrocycle Activity Cliffs"/>
</p>
<p align="center">
  <em><b>Figure 2. Real CycPeptMPDB Activity Cliffs.</b> (A) Single-stereocenter D/L epimer cliff (ID 5635 vs. ID 5634, 66-fold jump on an identical 2D graph). (B) Exposed amide NH vs. acyclic N-methyl-shielded macrocycle (ID 960 vs. ID 946, +2.51 logP / 324-fold jump).</em>
</p>

Open-source chiral 2D Morgan fingerprints paired with 26 RDKit descriptors (including a unit-tested, Proline-rejecting acyclic N-Me SMARTS) outperformed commercial-MOE CycPeptMP (**10-fold R² = 0.69 vs. 0.61**; **Level-2 Meta-Stack R² = 0.7045 [MLP] / MAE = 0.2981 [Huber]**) and lifted D/L stereoisomer cliff accuracy from **18.0% (R1) / 0.01% (R2)** to **80.2% (R1) / 64.2% (R2)**, whereas fast static local MMFF94s 3D conformers stayed trapped (`<ΔRg> = 0.007 Å`) and degraded accuracy across every regime (`p < 0.0005`).

<p align="center">
  <img src="figures/Fig2_Benchmark_Progression_v2.png" width="90%" alt="Cross-Regime Performance Progression vs CycPeptMP"/>
</p>
<p align="center">
  <em><b>Figure 3. Cross-Regime Benchmark Progression.</b> Open-source chiral 2D ensembles, ChameleonCyc-MP ring-invariant neural architecture, compact ESM-2 35M fusion (novel-scaffold R² = 0.4195), and Level-2 meta-stacking across Regimes R1, R2, and R4.</em>
</p>

---

### 2. Mechanistic Interpretability: Why Top-K SAEs Beat Dense PCA & Why ESM-2 Exhibits Inverse Scaling
Linear probing of frozen chemical (`ChemBERTa-77M-MTR/MLM`) and protein (`ESM-2 35M -> 150M -> 650M`) foundation models uncovered two fundamental architectural insights:
1. **Scaling-Invariant Chirality Blindness & Inverse OOD Scaling:** Scaling ESM-2 by `18.5x` (`35M -> 650M`) failed to fix D/L stereochemistry blindness (`R² = 0.376 -> 0.385`), and compact **ESM-2 35M** achieved the strongest novel-scaffold transfer (**R2 R² = 0.4195** vs. `0.3945` for 150M and `0.3943` for 650M).
2. **Sparse Top-K SAEs Prevent Tree Split Hijacking:** Inside-fold Dense PCA-32 hijacked **19–23%** of GBDT TreeSHAP attribution and starved chiral fingerprints, whereas strictly inside-fold **Top-K SAE (`1,248 -> 2,048, K = 32`, reconstruction `R² = 0.994`)** isolated concept-enriched chemical switches (`Acyclic N-Me`, `Exposed Amide NH`, `MaxRingSize`) taking a surgical **5.2–6.1%** TreeSHAP share and uniquely improving external-laboratory R3 generalization (`p = 0.002` vs. Dense PCA-32 and 50x matched random projections).

<p align="center">
  <img src="figures/Fig4_SAE_Interpretability_v2.png" width="90%" alt="Mechanistic Interpretability: LM Concept Blind Spots and Top-K SAE Feature Injection"/>
</p>
<p align="center">
  <em><b>Figure 4. Mechanistic Interpretability &amp; Top-K SAE Disentanglement.</b> (A) 5-fold linear concept probing exposing D/L stereochemical blindness across all language models. (B) Top concept-enriched SAE switches driving permeability shifts. (C) Leak-free inside-fold Top-K SAE-32 paired ΔR² gains over Dense PCA-32 and 50-trial L2-matched random controls.</em>
</p>

---

### 3. Structural Causal Validation: DoWhy Refutations, EconML DML & 1,652 Natural Matched Pairs
To separate genuine chemical mechanisms from scaffold and laboratory confounding, we constructed a domain-grounded chemical DAG controlling for 20 structural and publication confounders (leaving downstream mediators `TPSA`, `HBD`, and `cLogP` unconditioned):
- **Acyclic N-Methylation (`+1 N-Me`):** Passed all 3 DoWhy refutation gates (Placebo permutation `+0.000`, `p = 0.99`), with backdoor ATE **+0.247 logP**, non-linear **EconML LinearDML ATE = +0.058 logP** (`p < 10^-4`), and **+0.144 logP** across `1,652` real same-laboratory single-edit pairs.
- **Heterogeneous Treatment Effects (`CausalForestDML`):** Only `58.6%` of same-lab `+1 N-Me` edits improved permeability — CATE flipped from **`-0.013` in low-TPSA macrocycles (`<160 Å²`)** to **`+0.062` in high-TPSA macrocycles (`>235 Å²`)**, confirming that N-methylation helps exposed polar amides while hurting already-shielded scaffolds.
- **Bundled SAE Causal Mediation:** The 59-switch `S_NMe` SAE bundle retained a statistically significant incremental causal effect beyond raw RDKit N-Me counts (**EconML DML = +0.124 logP, p = 0.0255**), while the 33-switch `S_DL` bundle remained strictly null (**p = 0.998**), causally confirming language-model chirality blindness.

<p align="center">
  <img src="figures/Fig8_Causal_Validation.png" width="96%" alt="Structural Causal Validation via DoWhy and EconML"/>
</p>
<p align="center">
  <em><b>Figure 5. Structural Causal Validation.</b> (a) Domain-grounded chemical DAG. (b) Triangulation across DoWhy backdoor, refutation controls, EconML LinearDML, and 1,652 same-lab natural matched pairs. (c) Heterogeneous peptide-specific CATE across macrocycle TPSA regimes.</em>
</p>

---

### 4. Translational Deployment: Cellular Transfer, 3–5 Anchor Lab Calibration, Adaptive Conformal & 4D-Plus MD
- **Cellular Assay Generalization (`Caco-2`, `RRCK`, `MDCK`):** Chiral 2D LightGBM significantly outperformed non-chiral RF across all cellular benchmarks (`ΔR² = +0.060` to `+0.187`, `p <= 0.045`), and zero-overlap PAMPA priors improved Caco-2 novel-scaffold generalization (`ΔR² = +0.0228, p = 0.026`), while zero-shot PAMPA→Caco-2 collapse (`R = 0.043`) diagnosed active P-gp efflux vs. low-efflux RRCK/MDCK.
- **Few-Shot Cross-Lab Calibration:** Measuring just **3–5 local anchor peptides** in an unseen laboratory flipped external-lab `R3 R²` from **`-0.132` to `+0.187`** (`+0.249` at `k = 10`; Spearman `ρ`: `0.162 -> 0.514`).
- **Covariate-Shift Adaptive Conformal & 4D-Plus MD:** Localized Tanimoto kernel-weighted conformal calibration restored **~90% coverage across R1–R3** (`89.91% / 89.35% / 90.78%`), and mining **42 explicit-solvent Water vs. Hexane 4D-Plus MD features** across `1.032M` frames (`N = 5,135` peptides; `+1.32` IMHB surge in Hexane) selectively improved novel-scaffold OOD accuracy (`p = 0.003`).

<p align="center">
  <img src="figures/Fig9_CellAssay_and_FewShot_R3.png" width="96%" alt="Cell-Based Transfer and Few-Shot Cross-Lab Calibration"/>
</p>
<p align="center">
  <img src="figures/Fig10_AdaptiveConformal_Tobit_Steering.png" width="96%" alt="Adaptive Conformal Coverage, Dynamic Tobit Bounds, and SAE Steering"/>
</p>

---

## Practical Guide for Cyclic Peptide Designers

| Discovery Scenario | Recommended Open-Source Stack | Expected Accuracy & Operational Note |
| :--- | :--- | :--- |
| **In-Series SAR Optimization (R1)** | Chiral 2D LightGBM/XGBoost or Level-2 Meta-Stacking | **MAE ~0.30 logP** (~2.0-fold permeability error, approaching the ~2.3-fold inter-lab noise floor) |
| **Novel Macrocycle Scaffold Jump (R2)** | Chiral 2D + Compact **ESM-2 35M** (+ **4D-Plus MD** if trajectories available) + `ChameleonCyc-MP` | **R² = 0.42** (clamped) / **82.1% activity-cliff directional accuracy**; localized conformal restores **89.4% coverage** |
| **External Laboratory Deployment (R3)** | Chiral 2D + **Top-K SAE (32)** + **3–5 local anchor peptides** (Ridge-shrunk affine calibration) | Eliminates systematic inter-lab offsets (`R²: -0.132 -> +0.187`; **90.7% adaptive conformal coverage**) |

---

## Live Interactive Platform: `ChameleonCyc-Explorer v3`

Explore real CycPeptMPDB macrocycles, perform **live 2D backbone N-methylation & `(S) <-> (R)` stereocenter editing**, inspect **Exact TreeSHAP waterfalls**, clamp **Top-K SAE switches**, compare **Water vs. Hexane 4D-Plus MD chameleonicity**, and compute **peptide-specific EconML CATE** directly in your browser:

**Live Cloud Run App:** [https://chameleoncyc-explorer-189627569441.us-central1.run.app/](https://chameleoncyc-explorer-189627569441.us-central1.run.app/)

```bash
# Run locally with Streamlit
python app/build_explorer_bundle.py
streamlit run app/chameleoncyc_explorer.py --server.port=7860

# Or deploy via Docker
docker build -t chameleoncyc-explorer ./app
docker run -p 7860:7860 chameleoncyc-explorer
```

---

## Step-by-Step Reproducibility Guide

### 1. Clone & Install Environment
```bash
git clone https://github.com/bharathbolla/chameleoncyc-mp.git
cd chameleoncyc-mp
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r environment_lock.txt
```
Download `CycPeptMPDB_Peptide_All.csv` from [CycPeptMPDB](https://cycpeptmpdb.com/) and place it in `data/CycPeptMPDB_Peptide_All.csv`.

### 2. Reproduce All 6 Experimental Stages
```bash
# Stage 1: Forensic hygiene audit & deterministic R1-R4 splits
python src/e1_hygiene_splits.py

# Stage 2: Open-source chiral 2D baselines & Proline-rejecting N-Me SMARTS
python src/e2_refine_r2_and_baselines.py

# Stage 3: Dual-solvent local 3D negative control & ChameleonCyc-MP neural model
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

---

## Repository Map

```text
chameleoncyc-mp/
├── paper/                      # v11_FINAL Manuscript & Supporting Information (DOCX)
├── src/                        # 18 leak-free, reproducible experiment scripts (E1-E6, Rev1-Rev3, 4D-Plus)
├── scripts/figures/            # 300-DPI publication figure generation scripts
├── figures/                    # Clean 300-DPI manuscript & TOC graphics
├── app/                        # Deployed ChameleonCyc-Explorer v3 Streamlit web app + Dockerfile
├── results/                    # 16 verified JSON benchmark artifacts backing all manuscript tables & figures
├── data/                       # Dataset setup instructions (CycPeptMPDB)
├── environment_lock.txt        # Exact pinned Python environment (123 packages)
└── LICENSE                     # MIT License
```

---

## Citation

```bibtex
@article{bolla2026chameleoncyc,
  title   = {Disentangling Stereochemistry, Foundation-Model Scaling, and Mechanistic Interpretability in Cyclic Peptide Membrane Permeability Prediction},
  author  = {Bolla, Bharath Kumar and Upadhyayula, Raghavender Surya},
  journal = {Journal of Chemical Information and Modeling},
  year    = {2026},
  note    = {Submitted; code and interactive platform available at https://github.com/bharathbolla/chameleoncyc-mp}
}
```

## License
Released under the [MIT License](LICENSE).
