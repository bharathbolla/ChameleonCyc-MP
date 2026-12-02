# ChameleonCyc-MP: Disentangling Stereochemistry, Foundation-Model Scaling, and Mechanistic Interpretability in Cyclic Peptide Membrane Permeability Prediction

**Authors:** Bharath Kumar Bolla (Novartis, Hyderabad, India) and Raghavender Surya Upadhyayula (Amgen, Hyderabad, India)  
**Live Interactive Web App (`ChameleonCyc-Explorer v3`):** https://chameleoncyc-explorer-189627569441.us-central1.run.app/

## Repository Overview
This repository contains the complete, leak-free, 100% open-source modeling, mechanistic interpretability (Top-K Sparse Autoencoders + Exact TreeSHAP), structural causal validation (DoWhy + EconML DML/CausalForest), cross-assay transfer (PAMPA, Caco-2, RRCK, MDCK), explicit-solvent 4D-Plus MD benchmarking, and interactive web application codebase accompanying our *Journal of Chemical Information and Modeling* (JCIM) manuscript.

## Directory Structure
- `src/` — 18 reproducible end-to-end experimental scripts (`e1` through `e6`, `rev1`–`rev3`, and `4d_plus`):
  - `e1_hygiene_splits.py`: Pre-flight canonicalization, deduplication (`N = 6,889`), and deterministic `R1–R4` benchmark splits.
  - `e2_refine_r2_and_baselines.py`: Open-source chiral 2D Morgan FPs, Proline-rejecting acyclic N-Me SMARTS, and LightGBM/XGBoost/RF baselines.
  - `e3_dual_solvent_chameleon.py`: Dual-solvent local RDKit ETKDGv3/MMFF94s 3D conformer negative control.
  - `e4_chameleoncyc_mp.py`: Ring-invariant `ChameleonCyc-MP` Circular Monomer Graph Transformer, Tobit left-censored NLL, same-lab MMP loss, and split-conformal calibration.
  - `e5_*.py` & `e5b_plm_scaling_chirality_audit.py`: Frozen `ChemBERTa-77M` & `ESM-2 (35M/150M/650M)` probing, scaling audit, inside-fold Top-K SAE (`K = 32`), and Exact OOF TreeSHAP.
  - `run_e6_structural_causal_validation.py` & `run_e6_bundled_sae_causal_validation.py`: DoWhy backdoor + 3 refutation gates, EconML LinearDML/CausalForestDML, 1,652 same-lab N-Me pairs, and bundled SAE incremental mediation.
  - `run_rev1_cell_assay_transfer.py`, `run_rev2_fewshot_and_nonlinear.py`, `run_rev3_conformal_tobit_steering.py`, `run_4d_plus_r1_r2_r3_benchmark.py`: Caco-2/RRCK/MDCK transfer, few-shot R3 lab calibration, localized covariate-shift conformal calibration, dynamic per-source Tobit audit, decoder-space SAE steering, and explicit-solvent 4D-Plus MD benchmarking.
- `scripts/figures/` — Publication figure generation scripts (300 DPI).
- `app/` — `ChameleonCyc-Explorer v3` Streamlit web application + Dockerfile.
- `results/` — Saved JSON benchmark artifacts matching every reported table and figure.
- `environment_lock.txt` — Exact pinned Python dependencies (`pip freeze`).

## Quick Start
```bash
pip install -r environment_lock.txt
python src/e1_hygiene_splits.py
python src/e2_refine_r2_and_baselines.py
python src/e4_chameleoncyc_mp.py
python src/e5_agent4_sae_mech_interp.py
python src/run_e6_structural_causal_validation.py
```

## License
Released under the MIT License.
