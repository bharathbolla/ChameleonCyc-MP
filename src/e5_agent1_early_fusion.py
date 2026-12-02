#!/usr/bin/env python3
"""
Experiment E5 — Agent 1: Early-Fusion & CLM-vs-PLM Explorer (CPU-Only, Zero Leakage).

Evaluates 7 early-fusion models across:
  - R1: 10-Fold Random CV (Clamped [-8, -4])
  - R2: Balanced Hierarchical Scaffold OOD 5-Fold CV (Clamped [-8, -4])
  - R3: Leave-Source-Out 5-Fold CV (Clamped [-8, -4])
  - R4: Activity Cliffs & Stereoisomer Cliffs (evaluated on R1, R2, R3 OOF predictions)

All StandardScaler and PCA transforms are fit strictly inside each training fold.
Runs strictly on CPU (CUDA disabled) to avoid GPU contention with parallel agents.
Outputs:
  - results/e5/agent1_early_fusion.json
  - results/e5/agent1_oof.csv
"""

import os

# Strictly disable CUDA so parallel GPU agents have zero contention
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Relative-path resolution
SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from e2_refine_r2_and_baselines import (
    compute_features,
    compute_metrics,
    eval_r4_cliffs,
    paired_bootstrap_delta,
)

SEED = 42
N_BOOT = 2000
N_JOBS = min(8, max(1, (os.cpu_count() or 4) // 2))

PROC_DIR = ROOT / "data" / "processed"
E2_DIR = ROOT / "results" / "e2"
OUT_DIR = ROOT / "results" / "e5"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("E5_Agent1_EarlyFusion")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def build_fold_features(
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    X_fp: np.ndarray | None,
    X_desc: np.ndarray,
    X_lm: np.ndarray,
    pca_dim: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly inside-fold preprocessing:
      1. StandardScaler on 26 physicochemical descriptors (fit on train fold only).
      2. StandardScaler on LM embeddings (fit on train fold only).
      3. Optional PCA on scaled LM embeddings (fit on train fold only).
      4. Concatenate [optional chiral FP, scaled descriptors, (PCA-)scaled LM].
    """
    desc_scaler = StandardScaler()
    desc_tr = desc_scaler.fit_transform(X_desc[tr_idx])
    desc_te = desc_scaler.transform(X_desc[te_idx])

    lm_scaler = StandardScaler()
    lm_tr = lm_scaler.fit_transform(X_lm[tr_idx])
    lm_te = lm_scaler.transform(X_lm[te_idx])

    if pca_dim is not None:
        pca = PCA(n_components=pca_dim, svd_solver="randomized", random_state=seed)
        lm_tr = pca.fit_transform(lm_tr)
        lm_te = pca.transform(lm_te)

    parts_tr = [desc_tr.astype(np.float32), lm_tr.astype(np.float32)]
    parts_te = [desc_te.astype(np.float32), lm_te.astype(np.float32)]
    if X_fp is not None:
        parts_tr.insert(0, X_fp[tr_idx])
        parts_te.insert(0, X_fp[te_idx])

    return np.hstack(parts_tr), np.hstack(parts_te)


def fit_predict_early_fusion(
    model_type: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Fresh estimator instantiation per fold (CPU-only)."""
    if model_type == "lgbm":
        model = lgb.LGBMRegressor(
            n_estimators=600,
            num_leaves=63,
            learning_rate=0.04,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            min_child_samples=15,
            random_state=seed,
            n_jobs=N_JOBS,
            verbose=-1,
        )
        model.fit(X_tr, y_tr)
    elif model_type == "ridge":
        model = Ridge(alpha=300.0, random_state=seed)
        model.fit(X_tr, y_tr)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return model.predict(X_te).astype(np.float64)


def main():
    t0 = time.time()
    logger = setup_logger()
    logger.info(f"=== E5 AGENT 1: EARLY-FUSION & CLM-vs-PLM EXPLORER (CPU-only, n_jobs={N_JOBS}) ===")

    # 1. Load canonical dataset, splits, R4 MMPs, E2 OOF predictions, and cached LM embeddings
    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    r1 = json.loads((PROC_DIR / "r1_legacy_splits.json").read_text(encoding="utf-8"))
    r2 = json.loads((PROC_DIR / "r2_scaffold_ood_refined_splits.json").read_text(encoding="utf-8"))
    r3 = json.loads((PROC_DIR / "r3_leave_source_out_splits.json").read_text(encoding="utf-8"))
    mmp_df = pd.read_csv(PROC_DIR / "r4_activity_cliffs_mmp.csv")
    e2_oof = pd.read_csv(E2_DIR / "e2_oof_predictions.csv")
    lm_npz = np.load(PROC_DIR / "e5_pretrained_lm_embeddings.npz")

    n = len(df)
    assert len(e2_oof) == n, "E2 OOF length mismatch"
    assert (e2_oof["CycPeptMPDB_ID"].to_numpy() == df["CycPeptMPDB_ID"].to_numpy()).all(), "ID order mismatch"

    y_raw = df["logp_pampa"].to_numpy(dtype=np.float64)
    y_clamped = np.clip(y_raw, -8.0, -4.0)
    assert np.allclose(e2_oof["y_clamped"].to_numpy(dtype=np.float64), y_clamped, atol=1e-6), "y_clamped mismatch"
    low_conflict_mask = df["is_low_conflict"].to_numpy(dtype=bool)

    X_chemberta = np.nan_to_num(lm_npz["chemberta"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_pepclm = np.nan_to_num(lm_npz["pepclm"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_esm2 = np.nan_to_num(lm_npz["esm2"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    assert X_chemberta.shape == (n, 384)
    assert X_pepclm.shape == (n, 384)
    assert X_esm2.shape == (n, 480)

    X_clm = np.hstack([X_chemberta, X_pepclm])  # (6889, 768)
    X_dual = np.hstack([X_clm, X_esm2])         # (6889, 1248)
    logger.info(
        f"Loaded LM embeddings: CLM={X_clm.shape} (ChemBERTa-MTR+MLM), "
        f"ESM-2={X_esm2.shape}, DualLM={X_dual.shape}"
    )

    # 2. Compute E2 Chiral FP + 26 PhysChem descriptors (exact parity with E2)
    _, X_fp_chiral, X_desc, _ = compute_features(df["canonical_smiles"].tolist(), logger)

    # 3. Define the 7 early-fusion models
    # Tuple: (model_name, model_type, use_fp, X_lm_matrix, pca_dim)
    model_specs = [
        ("PLM_ESM2_LGBM", "lgbm", False, X_esm2, 64),
        ("CLM_Only_LGBM", "lgbm", False, X_clm, 96),
        ("Dual_LM_Ridge", "ridge", False, X_dual, None),
        ("Dual_LM_LGBM", "lgbm", False, X_dual, 96),
        ("Early_E2_plus_CLM_LGBM", "lgbm", True, X_clm, 64),
        ("Early_E2_plus_PLM_LGBM", "lgbm", True, X_esm2, 64),
        ("Early_E2_plus_DualLM_LGBM", "lgbm", True, X_dual, 96),
    ]

    # Regimes & E2 best comparator per regime
    cv_configs = [
        (
            "R1_10Fold_CV_Clamped",
            np.array(r1["cv10_fold_ids"], dtype=int),
            10,
            "XGB_Chiral_PhysChem",
            "R1_10Fold_CV_Clamped__XGB_Chiral_PhysChem",
        ),
        (
            "R2_Hierarchical_OOD_Clamped",
            np.array(r2["fold_ids"], dtype=int),
            int(r2["n_folds"]),
            "LGBM_Chiral_PhysChem",
            "R2_Hierarchical_OOD_Clamped__LGBM_Chiral_PhysChem",
        ),
        (
            "R3_Leave_Source_Out_Clamped",
            np.array(r3["fold_ids"], dtype=int),
            int(r3["n_folds"]),
            "RF_Chiral_PhysChem",
            "R3_Leave_Source_Out_Clamped__RF_Chiral_PhysChem",
        ),
    ]

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "agent": "Agent1_EarlyFusion_CLM_vs_PLM",
        "device": "CPU",
        "n_samples": n,
        "n_bootstrap": N_BOOT,
        "target_convention": "clamped_[-8,-4]",
        "e2_best_comparators": {},
        "regimes": {},
        "bootstrap_vs_e2_best": {},
        "r4_cliffs": {},
    }

    oof_store = {}

    for reg_name, fold_arr, n_f, e2_best_name, e2_col in cv_configs:
        logger.info(f"--- Evaluating {reg_name} ({n_f} folds) ---")
        e2_best_oof = e2_oof[e2_col].to_numpy(dtype=np.float64)
        e2_best_metrics = compute_metrics(y_clamped, e2_best_oof)
        results["e2_best_comparators"][reg_name] = {
            "model": e2_best_name,
            "all": e2_best_metrics,
            "conflict_excluded_sd_le_05": compute_metrics(
                y_clamped[low_conflict_mask], e2_best_oof[low_conflict_mask]
            ),
        }
        logger.info(f"  [E2 Best Ref: {e2_best_name}] ALL={e2_best_metrics}")

        results["regimes"][reg_name] = {}
        results["bootstrap_vs_e2_best"][reg_name] = {}
        results["r4_cliffs"][reg_name] = {}
        oof_store[reg_name] = {}

        for mname, mtype, use_fp, X_lm, pca_dim in model_specs:
            tm0 = time.time()
            oof = np.zeros(n, dtype=np.float64)
            X_fp_use = X_fp_chiral if use_fp else None

            for f in range(n_f):
                te_idx = np.where(fold_arr == f)[0]
                tr_idx = np.where(fold_arr != f)[0]
                X_tr, X_te = build_fold_features(
                    tr_idx, te_idx, X_fp_use, X_desc, X_lm, pca_dim, seed=SEED + f
                )
                oof[te_idx] = fit_predict_early_fusion(
                    mtype, X_tr, y_clamped[tr_idx], X_te, seed=SEED + f
                )

            oof_store[reg_name][mname] = oof
            m_all = compute_metrics(y_clamped, oof)
            m_lowconf = compute_metrics(y_clamped[low_conflict_mask], oof[low_conflict_mask])
            results["regimes"][reg_name][mname] = {
                "all": m_all,
                "conflict_excluded_sd_le_05": m_lowconf,
                "elapsed_s": round(time.time() - tm0, 2),
            }

            # 2,000-replicate paired stratified bootstrap vs E2 best on this regime
            boot = paired_bootstrap_delta(
                y_clamped, oof, e2_best_oof, n_boot=N_BOOT, seed=SEED
            )
            results["bootstrap_vs_e2_best"][reg_name][mname] = boot

            # R4 Activity Cliffs & Stereoisomer Cliffs
            r4_st = eval_r4_cliffs(mmp_df, y_clamped, oof)
            results["r4_cliffs"][reg_name][mname] = r4_st

            logger.info(
                f"  [{reg_name}] {mname} ({results['regimes'][reg_name][mname]['elapsed_s']}s): "
                f"MAE={m_all['MAE']:.4f} RMSE={m_all['RMSE']:.4f} R2={m_all['R2']:.4f} "
                f"Spearman={m_all['Spearman']:.4f} | "
                f"ΔMAE vs {e2_best_name}={boot['delta_MAE']['mean']:+.4f} "
                f"(p={boot['delta_MAE']['p_value']:.4g}) | "
                f"R4 Cliffs={r4_st['activity_cliffs_ge1']['dir_acc_pct']:.2f}% "
                f"StereoCliffs={r4_st['stereoisomer_cliffs_ge1']['dir_acc_pct']:.2f}%"
            )

    # 4. Save OOF predictions CSV
    oof_df = pd.DataFrame(
        {
            "CycPeptMPDB_ID": df["CycPeptMPDB_ID"],
            "y_raw": y_raw,
            "y_clamped": y_clamped,
        }
    )
    for reg_name, _, _, _, _ in cv_configs:
        for mname, _, _, _, _ in model_specs:
            oof_df[f"{reg_name}__{mname}"] = np.round(oof_store[reg_name][mname], 5)

    oof_path = OUT_DIR / "agent1_oof.csv"
    oof_df.to_csv(oof_path, index=False)

    # 5. Save results JSON
    elapsed = round(time.time() - t0, 2)
    results["elapsed_seconds"] = elapsed
    json_path = OUT_DIR / "agent1_early_fusion.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    logger.info(f"Saved OOF CSV -> {oof_path}")
    logger.info(f"Saved JSON    -> {json_path}")
    logger.info(f"=== AGENT 1 COMPLETED SUCCESSFULLY in {elapsed}s ===")


if __name__ == "__main__":
    main()
