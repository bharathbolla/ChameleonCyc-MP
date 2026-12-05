<div align="center">

# ChameleonCyc-MP: Disentangling Stereochemistry, Foundation-Model Scaling, and Mechanistic Interpretability in Cyclic Peptide Membrane Permeability Prediction

**Bharath Kumar Bolla** (Novartis, Hyderabad, India) & **Raghavender Surya Upadhyayula** (Amgen, Hyderabad, India)

**100% open-source benchmarking across 6,889 audited macrocycles, a 3-modality ring-invariant neural architecture (`ChameleonCyc-MP`), stereochemical activity-cliff dissection, ESM-2 inverse-scaling audit, inside-fold Top-K Sparse Autoencoders + Exact TreeSHAP, DoWhy/EconML structural causal validation, explicit-solvent 4D-Plus MD (1.032M frames), and an interactive web platform (`ChameleonCyc-Explorer v3`).**

[![Manuscript v12](https://img.shields.io/badge/Manuscript-v12_FINAL_DOCX-0F2942?style=for-the-badge)](paper/ChameleonCyc_MP_Manuscript_v12.docx)
[![Supporting Info v12](https://img.shields.io/badge/Supplement-Tables_S1--S13_+_Figs_S1--S16-047857?style=for-the-badge)](paper/ChameleonCyc_MP_Supporting_Information_v12.docx)
[![Live Web App](https://img.shields.io/badge/Live_App-ChameleonCyc--Explorer_v3-003366?style=for-the-badge&logo=streamlit&logoColor=white)](https://chameleoncyc-explorer-189627569441.us-central1.run.app/)
[![CycPeptMPDB](https://img.shields.io/badge/Datasets-R1--R4_Splits_%2B_6%2C889_PAMPA-0F766E?style=for-the-badge)](data/)
[![Cellular Assays](https://img.shields.io/badge/Cell_Transfer-Caco--2_%7C_RRCK_%7C_MDCK-7C3AED?style=for-the-badge)](src/run_rev1_cell_assay_transfer.py)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](environment_lock.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

</div>

<p align="center">
  <img src="figures/Fig1_JCIM_Master_Architecture.png" width="96%" alt="ChameleonCyc-MP End-to-End Architecture and Mechanistic Interpretability Pipeline"/>
</p>
<p align="center">
  <em><b>Figure 1. End-to-End Open-Source Framework.</b> Leak-free four-regime evaluation (R1–R4), multimodal ring-invariant ChameleonCyc-MP with Tobit left-censoring and split-conformal calibration, frozen foundation-model probing &amp; ESM-2 scaling audit, and inside-fold Top-K Sparse Autoencoder (SAE) disentanglement with Exact TreeSHAP attribution.</em>
</p>

---

## `ChameleonCyc-MP`: 3-Modality Ring-Invariant Architecture (`1,396,179` Params)

**ChameleonCyc-MP** is a lightweight (`1.40M` parameters, `618.61 MB` peak CUDA VRAM), **multimodal PyTorch architecture** combining **three distinct structural modalities** via gated cross-scale fusion:
1. **Cyclic HELM Monomer Ring (`284,113` params):** `2-Layer Circular Monomer Graph Transformer` (`4` heads, `d = 128`) with exact learnable circular topological distance bias `B(min(|i−j|, L−|i−j|))` — eliminating start/end seam bias without 60× sequence augmentation.
2. **Chiral 2D Morgan Fingerprints (`861,888` params):** 2-layer MLP (`2,048 → 384 → 192`) encoding open-source RDKit chirality-aware neighborhoods (`r = 2` & `r = 3`).
3. **26 Open-Source RDKit Physicochemical Descriptors (`9,120` params):** 2-layer MLP (`26 → 96 → 64`) covering polarity, lipophilicity, ring size, D/L stereochemical balance, and a unit-tested, **Proline-excluded acyclic N-methyl amide SMARTS** counter.

**Why It Generalizes Out-of-Distribution (OOD):** Trained jointly under **Tobit left-censored negative log-likelihood** (assay floor `−8.0`) and **matched-pair activity-cliff SmoothL1 loss (`λ = 0.35`)**, hybridizing `ChameleonCyc-MP` with chiral trees achieves our **highest novel-scaffold activity-cliff directional accuracy (`82.1%`)**, calibrated **89.9% conformal coverage** (`0.88` below-detection AUROC), and strong OOD censored-peptide detection (`0.78` AUROC on unseen scaffolds).

<p align="center">
  <img src="figures/Fig_SI_ChameleonCyc_MP_LayerArchitecture.png" width="96%" alt="ChameleonCyc-MP Exact Layer-by-Layer PyTorch Architecture and Tensor Dimensions"/>
</p>
<p align="center">
  <em><b>ChameleonCyc-MP Layer-by-Layer Architecture (Supporting Information, Figure S13 &amp; Table S8).</b> Exact PyTorch tensor dimensions, activations, and parameter counts summing to 1,396,179 (1.40M) trainable parameters.</em>
</p>

---

## Four-Regime Leak-Free Generalization Benchmark (`data/`)

Existing permeability predictors often rely on proprietary commercial descriptors (MOE) and optimistic random splits. We audit every model across **four progressively harder generalization regimes** (all deterministic splits archived in [`data/`](data/)):
- **Regime R1 (In-Series ID):** 10-fold CV + Kennard–Stone holdout + dedicated calibration partition (`val_cal = 344`).
- **Regime R2 (Novel-Scaffold OOD):** 5-fold balanced hierarchical scaffold clustering (`108` chemical families, `1,377–1,378` peptides/fold).
- **Regime R3 (External-Laboratory OOD):** 5-fold Leave-One-Source-Out across `35` literature publications.
- **Regime R4 (Matched-Pair SAR & Activity Cliffs):** Comparing closely related peptides within the same study (`Tanimoto ≥ 0.70` or identical 2D connectivity) yields **`2,850,764` matched pairs**, **`707,846` large activity cliffs (`|ΔlogP| ≥ 1.0`, ≥10-fold jump)**, and **`11,222` exact D/L stereoisomer cliffs**.

---

## Visual Walkthrough of Core Scientific Findings (`v12_FINAL`)

### 1. Stereochemistry & Pure Single-N-Methylation Activity Cliffs
A pre-flight audit of `6,889` unique canonical PAMPA peptides revealed that **65.9% (`4,539 / 6,889`) are D/L stereoisomers** collapsing onto only `2,350` unique 2D connectivity graphs. A single `(S) → (R)` epimer flip triggers a **66-fold** jump on an identical 2D graph (`ID 5635 vs. 5634`), while a pure **zero-inversion single backbone N-methylation (`+14.03 Da`)** triggers a **51-fold** jump (`ID 3033 vs. 3055`).

<p align="center">
  <img src="figures/Fig2_Macrocycle_Structures_Cliffs.png" width="92%" alt="Real CycPeptMPDB Macrocycle Activity Cliffs"/>
</p>
<p align="center">
  <em><b>Figure 2. Real CycPeptMPDB Activity Cliffs.</b> (A) Single-stereocenter D/L epimer cliff (ID 5635 vs. ID 5634, 2021_Comeau; Non-Chiral Tanimoto = 1.00, Chiral = 0.88, ΔMW = 0.00 Da, 66-fold jump). (B) Zero-inversion single backbone N-methylation matched molecular pair (ID 3033 vs. ID 3055, 2020_Townsend; Chiral Tanimoto = 0.90, Non-Chiral = 0.92, ΔMW = +14.03 Da, 51-fold jump).</em>
</p>

### 2. Novel-Scaffold Activity Cliffs & Adaptive Multi-Modal Meta-Stacking
Open-source chiral 2D trees outperformed commercial-MOE CycPeptMP (**10-fold `R² = 0.69 vs. 0.61`**; **Level-2 Meta-Stack `R² = 0.70`, `MAE = 0.30`**), while convex NNLS meta-stacking dynamically shifted weight to **`9.3%` ESM-2 35M** on novel scaffolds (**R2**) and **`22.9%` ChemBERTa** across unseen laboratories (**R3**).

<p align="center">
  <img src="figures/Fig3_Cliffs_and_MetaStack_v12.png" width="94%" alt="Novel-Scaffold Activity Cliffs and Adaptive Convex Meta-Stacker Weights"/>
</p>
<p align="center">
  <em><b>Figure 3. Novel-Scaffold Activity Cliffs &amp; Adaptive Meta-Stacking.</b> (A) Regime R2/R4 directional accuracy across all same-lab cliffs and exact D/L stereoisomer cliffs (0.0% non-chiral vs. 63.1% chiral). (B) Convex Meta-Stacker (NNLS) normalized voting weights across R1, R2, and R3.</em>
</p>

### 3. Mechanistic Interpretability: Linear Concept Probing & Inside-Fold Top-K SAEs
Linear probing revealed that pretrained chemical (`ChemBERTa-77M`) and protein (`ESM-2 35M → 650M`) models remain **blind to D/L stereochemistry (`R² = 0.38–0.41`)**, and compact **ESM-2 35M** outperforms larger 150M/650M backbones on novel scaffolds (**R2 `R² = 0.42`**). Strictly **inside-fold Top-K SAEs (`1,248 → 2,048, K = 32`, `5.12M` params)** isolate concept-enriched chemical switches (`Acyclic N-Me`, `Exposed Amide NH`) that outperform Dense PCA-32 and matched random projections across every regime (`p ≤ 0.002`).

<p align="center">
  <img src="figures/Fig4_SAE_Interpretability_v12.png" width="94%" alt="Mechanistic Interpretability: LM Concept Probing and Top-K SAE Disentanglement"/>
</p>
<p align="center">
  <em><b>Figure 4. Mechanistic Interpretability &amp; Top-K SAE Disentanglement.</b> (A) Linear concept probing exposing D/L stereochemical blindness. (B) Top-8 unsupervised monosemantic SAE switches ranked by ΔlogP. (C) Leak-free inside-fold Top-K SAE paired ΔR² gains over Dense PCA-32, matched random projections, and Chiral 2D LightGBM.</em>
</p>

### 4. Structural Causal Validation (`DoWhy`, `EconML` & `1,652` Natural Matched Pairs)
Controlling for 20 structural and laboratory confounders (while leaving mediators `TPSA`, `HBD`, `cLogP` unconditioned) confirmed a robust positive causal effect for **acyclic N-methylation** (`+0.06` EconML DML, `+0.25` DoWhy backdoor, `+0.14` across `1,652` real same-lab matched pairs; null placebo `+0.000`) and an opposite negative causal effect for **exposed amide NH donors** (`−0.05` DML).

<p align="center">
  <img src="figures/Fig5_Causal_Validation_v12.png" width="94%" alt="Structural Causal Validation via DoWhy and EconML"/>
</p>
<p align="center">
  <em><b>Figure 5. Structural Causal Validation.</b> (A) Domain-grounded chemical DAG. (B) Causal ATE triangulation across DoWhy backdoor, refutation stress tests, EconML LinearDML, and 1,652 natural same-lab pairs. (C) EconML CausalForestDML heterogeneous CATE across macrocycle TPSA regimes.</em>
</p>

### 5. Translational Deployment: Real Cell Transfer (`Caco-2`, `RRCK`) & Few-Shot Lab Calibration
Chiral 2D generalized decisively across human/canine cell monolayers (`Caco-2 CV R² = 0.70`, `OOD = 0.47 → 0.49` with PAMPA transfer; `RRCK CV = 0.63`), while **3–5 local anchor peptides** flipped external-lab **R3 `R²`** from **`−0.13` to `+0.19`** (`+0.25` at `k = 10`). Explicit-solvent **4D-Plus MD** (`5,160` paired Water/Hexane trajectories, `1.032M` frames, `+1.32` IMHB surge in Hexane) selectively improved novel-scaffold OOD (`R² = 0.31 vs. 0.30`).

<p align="center">
  <img src="figures/Fig6_CellAssay_and_FewShot_v12.png" width="94%" alt="Cell-Based Assay Transfer and Few-Shot Lab Calibration"/>
</p>
<p align="center">
  <em><b>Figure 6. Translational Cell-Based Transfer &amp; Few-Shot Cross-Lab Calibration.</b> (A) Out-of-fold R² across Caco-2 and low-efflux RRCK monolayers. (B) Held-out Regime R3 few-shot calibration curves (k = 0–10 lab anchor peptides across 100 trials).</em>
</p>

---

## Live Interactive Platform: `ChameleonCyc-Explorer v3`

**Live Cloud Run App:** [https://chameleoncyc-explorer-189627569441.us-central1.run.app/](https://chameleoncyc-explorer-189627569441.us-central1.run.app/)

```bash
# Run locally with Streamlit
python app/build_explorer_bundle.py
streamlit run app/chameleoncyc_explorer.py --server.port=7860
```

---

## Repository Map (`v12_FINAL`)

```text
chameleoncyc-mp/
├── paper/                      # v12_FINAL Manuscript & Supporting Information (DOCX)
├── data/                       # Audited PAMPA CSV (N=6,889), R1/R2/R3 JSON splits, R4 Activity Cliffs Excel summary
├── src/                        # Reproducible experiment scripts (E1-E6, Rev1-Rev3, 4D-Plus, figure builders)
├── figures/                    # Clean 300-DPI v12 manuscript & architecture PNGs (zero internal codes)
├── app/                        # Deployed ChameleonCyc-Explorer v3 Streamlit web app + Dockerfile
├── results/                    # Verified JSON benchmark artifacts backing every manuscript table & figure
├── environment_lock.txt        # Exact pinned Python environment
└── LICENSE                     # MIT License
```

## Citation

```bibtex
@article{bolla2026chameleoncyc,
  title   = {Disentangling Stereochemistry, Foundation-Model Scaling, and Mechanistic Interpretability in Cyclic Peptide Membrane Permeability Prediction},
  author  = {Bolla, Bharath Kumar and Upadhyayula, Raghavender Surya},
  year    = {2026},
  note    = {Preprint / Submitted; code, splits, and interactive platform at https://github.com/bharathbolla/ChameleonCyc-MP}
}
```

## License
Released under the [MIT License](LICENSE).
