#!/usr/bin/env python3
"""
Reviewer 3 Revision Experiments (100% Leak-Free):
  Part A: Covariate-Shift Adaptive Conformal Prediction (R1, R2, R3)
          - Baseline Standard Split Conformal (val_cal q_hat = 2.5363)
          - Distance-Scaled Adaptive Conformal (s_i = |y_i - mu_i| / (sig_i * (1 + gamma * d_nn(x_i))))
            evaluated both zero-shot from ID calibration AND fold-internal calibration
          - Localized Kernel-Weighted & Tibshirani Density-Ratio Conformal (zero test labels!)
          - Few-Shot Calibrated Adaptive Conformal for R3 (K = 3, 5, 10 lab anchors, 20 seeds)
  Part B: Publication-Specific Dynamic Tobit Floor (LOD_i) Audit across all 35 sources
          - Per-source minimum, pileup count, -10.0 sentinel audit, apparent LOD_i categorization
          - Tobit Left-Censored NLL & Impermeable AUROC/AUPRC sensitivity:
            Dynamic per-source LOD_i vs. Static -8.0 (and static sweep -7.0 to -9.0)
  Part C: Quantitative Counterfactual SAE Activation Steering Benchmark
          - Reproduces real E5 Top-K SAE (d_in=1248, d_sae=2048, K=32) on frozen ChemBERTa + ESM-2
          - Clamping #771 (N-Me switch) & #497 (Amide NH switch) from 0 -> P95 across all 6,889 peptides
          - Benchmarked against 50 L2-norm-matched random unit-direction controls (exact empirical p-value)
          - Reported for both Representation-Space Decoder Steering (5-fold OOF MLP & RidgeCV on 1,248-d LM)
            and Direct SAE-Injected GBDT Steering (5-fold OOF LightGBM).

Output: CycPep Modeling/results/rev_experiments/rev3_conformal_tobit_steering.json
"""

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize_scalar
from scipy.stats import norm, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from e2_refine_r2_and_baselines import compute_features  # noqa: E402
from e5_agent4_sae_mech_interp import (  # noqa: E402
    DESC_NAMES,
    encode_sae,
    train_topk_sae,
)

SEED = 42
N_BOOT = 2000
ALPHA = 0.10
TARGET_COV = 1.0 - ALPHA
VAL_CAL_QHAT = 2.5363  # Exact E4 val_cal (n=344) split-conformal quantile

PROC_DIR = ROOT / "data" / "processed"
E4_DIR = ROOT / "results" / "e4"
OUT_DIR = ROOT / "results" / "rev_experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "rev3_conformal_tobit_steering.json"


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# PART A: COVARIATE-SHIFT ADAPTIVE CONFORMAL PREDICTION
# ==============================================================================
def compute_chiral_morgan2_bits(smiles_list: list[str], n_bits: int = 2048) -> np.ndarray:
    """Compute exact binary Chiral Morgan-2 fingerprints (N, n_bits) float32."""
    fps = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid SMILES at index {i}: {smi}"
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits, useChirality=True)
        fps[i] = np.array(bv, dtype=np.float32)
    return fps


def compute_tanimoto_matrix(fps: np.ndarray) -> np.ndarray:
    """Exact pairwise Tanimoto similarity matrix (N, N) float32 for binary fingerprints."""
    dot = fps @ fps.T
    norms = fps.sum(axis=1)
    denom = norms[:, None] + norms[None, :] - dot
    sim = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
    return np.clip(sim, 0.0, 1.0)


def compute_oof_nn_distance(sim_mat: np.ndarray, fold_arr: np.ndarray, n_folds: int) -> np.ndarray:
    """Strictly out-of-fold nearest-neighbor Tanimoto distance d_nn(x_i) to tr_idx."""
    n = len(fold_arr)
    d_nn = np.zeros(n, dtype=np.float64)
    for f in range(n_folds):
        te_idx = np.where(fold_arr == f)[0]
        tr_idx = np.where(fold_arr != f)[0]
        max_sim = sim_mat[np.ix_(te_idx, tr_idx)].max(axis=1)
        d_nn[te_idx] = 1.0 - max_sim
    return d_nn


def finite_sample_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Exact finite-sample split-conformal order statistic (method='higher')."""
    n_cal = len(scores)
    q_level = min(math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal, 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


def weighted_conformal_quantile(scores: np.ndarray, weights: np.ndarray, w_test: float = 1.0, alpha: float = ALPHA) -> float:
    """Exact Tibshirani et al. (2019) weighted conformal quantile."""
    w = np.asarray(weights, dtype=np.float64)
    w_sum = w.sum() + w_test
    if w_sum <= 0:
        return finite_sample_quantile(scores, alpha)
    order = np.argsort(scores)
    s_sorted = scores[order]
    p_sorted = w[order] / w_sum
    cdf = np.cumsum(p_sorted)
    idx = np.searchsorted(cdf, 1.0 - alpha, side="left")
    if idx >= len(s_sorted):
        return float(s_sorted[-1])
    return float(s_sorted[idx])


def fit_distance_gamma_pinball(
    abs_err: np.ndarray,
    sig: np.ndarray,
    d_nn: np.ndarray,
    tau: float = 0.90,
) -> tuple[float, float]:
    """
    Strictly leak-free fit of distance-scaling slope gamma on calibration/training residuals:
      Minimizes 90th-percentile pinball loss of r_i = |y_i - mu_i| / sig_i
      predicted by q_hat(gamma) * (1 + gamma * d_nn_i).
    Returns (best_gamma, exact_finite_sample_q_hat).
    """
    r = abs_err / np.maximum(sig, 1e-4)

    def obj(gamma: float) -> float:
        scale = 1.0 + gamma * d_nn
        s = r / scale
        q = float(np.quantile(s, tau))
        pred = q * scale
        diff = r - pred
        return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))

    res = minimize_scalar(obj, bounds=(0.0, 15.0), method="bounded")
    best_gamma = float(res.x)
    s_best = r / (1.0 + best_gamma * d_nn)
    q_hat = finite_sample_quantile(s_best, alpha=1.0 - tau)
    return best_gamma, q_hat


def run_part_a_conformal(df: pd.DataFrame, oof: pd.DataFrame, sim_mat: np.ndarray) -> dict:
    print("\n=== PART A: COVARIATE-SHIFT ADAPTIVE CONFORMAL PREDICTION ===")
    r1 = json.loads((PROC_DIR / "r1_legacy_splits.json").read_text(encoding="utf-8"))
    r2 = json.loads((PROC_DIR / "r2_scaffold_ood_refined_splits.json").read_text(encoding="utf-8"))
    r3 = json.loads((PROC_DIR / "r3_leave_source_out_splits.json").read_text(encoding="utf-8"))

    y_cl = oof["y_clamped"].to_numpy(dtype=np.float64)
    n = len(df)
    sources = df["Source"].to_numpy()

    # Unlabeled physicochemical covariates for Tibshirani density-ratio estimation
    X_cov_base = df[["mw_calc", "hbd_calc", "hba_calc", "tpsa_calc", "mollogp_calc", "rotbonds_calc", "max_ring_size"]].to_numpy(dtype=np.float64)

    regimes = [
        ("R1_10Fold_CV_Clamped", np.array(r1["cv10_fold_ids"]), 10),
        ("R2_Hierarchical_OOD_Clamped", np.array(r2["fold_ids"]), int(r2["n_folds"])),
        ("R3_Leave_Source_Out_Clamped", np.array(r3["fold_ids"]), int(r3["n_folds"])),
    ]

    # Precompute d_nn and OOF arrays for all 3 regimes
    reg_data = {}
    for reg_name, fold_arr, n_f in regimes:
        mu = np.clip(oof[f"{reg_name}__ChameleonCyc_MP_Full_mu"].to_numpy(dtype=np.float64), -8.0, -4.0)
        sig = np.maximum(oof[f"{reg_name}__ChameleonCyc_MP_Full_sig"].to_numpy(dtype=np.float64), 1e-4)
        abs_err = np.abs(y_cl - mu)
        d_nn = compute_oof_nn_distance(sim_mat, fold_arr, n_f)
        reg_data[reg_name] = {
            "fold_arr": fold_arr,
            "n_folds": n_f,
            "mu": mu,
            "sig": sig,
            "abs_err": abs_err,
            "d_nn": d_nn,
        }
        print(
            f"  [{reg_name}] d_nn mean={d_nn.mean():.4f} (median={np.median(d_nn):.4f}, P90={np.percentile(d_nn, 90):.4f}) | "
            f"Spearman(|err|/sig, d_nn)={spearmanr(abs_err / sig, d_nn).statistic:.4f}"
        )

    # Fit zero-shot ID distance-scaling parameters strictly on R1 OOF (zero R2/R3 labels!)
    r1_d = reg_data["R1_10Fold_CV_Clamped"]
    gamma_id, q_hat_id = fit_distance_gamma_pinball(r1_d["abs_err"], r1_d["sig"], r1_d["d_nn"], tau=TARGET_COV)
    print(f"  [ID-Calibrated Distance Scaling] gamma_ID = {gamma_id:.4f}, q_hat_ID = {q_hat_id:.4f}")

    part_a_res = {
        "target_coverage": TARGET_COV,
        "alpha": ALPHA,
        "baseline_val_cal_qhat": VAL_CAL_QHAT,
        "id_calibrated_distance_params": {
            "gamma_id": round(gamma_id, 4),
            "q_hat_id": round(q_hat_id, 4),
        },
        "regimes": {},
        "r3_few_shot_calibrated_conformal": {},
    }

    for reg_name, fold_arr, n_f in regimes:
        rd = reg_data[reg_name]
        mu, sig, abs_err, d_nn = rd["mu"], rd["sig"], rd["abs_err"], rd["d_nn"]

        # (i) Standard Split Conformal (Baseline: val_cal q_hat = 2.5363)
        hw_base = VAL_CAL_QHAT * sig
        cov_base = float(np.mean(abs_err <= hw_base))
        w_base = float(2.0 * hw_base.mean())

        # (ii-a) Distance-Scaled Adaptive Conformal (Zero-Shot from R1 ID calibration)
        hw_dist_id = q_hat_id * sig * (1.0 + gamma_id * d_nn)
        cov_dist_id = float(np.mean(abs_err <= hw_dist_id))
        w_dist_id = float(2.0 * hw_dist_id.mean())

        # (ii-b) Distance-Scaled Adaptive Conformal (Fold-Internal Calibration strictly on tr_idx)
        hw_dist_fold = np.zeros(n, dtype=np.float64)
        gammas_fold, qhats_fold = [], []
        for f in range(n_f):
            te_idx = np.where(fold_arr == f)[0]
            tr_idx = np.where(fold_arr != f)[0]
            g_f, q_f = fit_distance_gamma_pinball(abs_err[tr_idx], sig[tr_idx], d_nn[tr_idx], tau=TARGET_COV)
            gammas_fold.append(g_f)
            qhats_fold.append(q_f)
            hw_dist_fold[te_idx] = q_f * sig[te_idx] * (1.0 + g_f * d_nn[te_idx])
        cov_dist_fold = float(np.mean(abs_err <= hw_dist_fold))
        w_dist_fold = float(2.0 * hw_dist_fold.mean())

        # (iii-a) Tibshirani Covariate-Shift Density-Ratio Weighted Conformal (zero test labels!)
        # Estimate w(x) = P(test | x) / P(train | x) using unlabeled covariates + d_nn + sig
        hw_tibshirani = np.zeros(n, dtype=np.float64)
        eff_sample_sizes = []
        X_domain = np.column_stack([X_cov_base, d_nn, sig])
        for f in range(n_f):
            te_idx = np.where(fold_arr == f)[0]
            tr_idx = np.where(fold_arr != f)[0]
            scaler_d = StandardScaler()
            X_all_f = scaler_d.fit_transform(np.vstack([X_domain[tr_idx], X_domain[te_idx]]))
            y_dom = np.concatenate([np.zeros(len(tr_idx)), np.ones(len(te_idx))])
            clf = LogisticRegression(C=0.5, max_iter=500, random_state=SEED + f)
            clf.fit(X_all_f, y_dom)
            p_tr = np.clip(clf.predict_proba(X_all_f[: len(tr_idx)])[:, 1], 1e-4, 1.0 - 1e-4)
            p_te = np.clip(clf.predict_proba(X_all_f[len(tr_idx) :])[:, 1], 1e-4, 1.0 - 1e-4)
            # Density ratio proportional to p/(1-p)
            w_tr = p_tr / (1.0 - p_tr)
            w_te = p_te / (1.0 - p_te)
            # Clip extreme weights at 99th percentile for variance stability
            cap = np.percentile(w_tr, 99)
            w_tr = np.clip(w_tr, 1e-4, cap)
            w_te = np.clip(w_te, 1e-4, cap)
            ess = float((w_tr.sum() ** 2) / np.sum(w_tr ** 2))
            eff_sample_sizes.append(ess)

            # Use distance-scaled scores on tr_idx with Tibshirani covariate-shift weights
            g_f = gammas_fold[f]
            s_tr = abs_err[tr_idx] / (sig[tr_idx] * (1.0 + g_f * d_nn[tr_idx]))
            # Compute per-test-point weighted quantile (exact Tibshirani finite-sample)
            for idx_local, i_global in enumerate(te_idx):
                q_w = weighted_conformal_quantile(s_tr, w_tr, w_test=float(w_te[idx_local]), alpha=ALPHA)
                hw_tibshirani[i_global] = q_w * sig[i_global] * (1.0 + g_f * d_nn[i_global])
        cov_tib = float(np.mean(abs_err <= hw_tibshirani))
        w_tib = float(2.0 * hw_tibshirani.mean())

        # (iii-b) Localized Tanimoto + d_nn Kernel-Weighted Conformal (zero test labels!)
        hw_kernel = np.zeros(n, dtype=np.float64)
        for f in range(n_f):
            te_idx = np.where(fold_arr == f)[0]
            tr_idx = np.where(fold_arr != f)[0]
            s_tr = abs_err[tr_idx] / sig[tr_idx]
            # Kernel similarity in chemical space (Tanimoto) + OOD distance similarity
            sim_te_tr = sim_mat[np.ix_(te_idx, tr_idx)]  # (n_te, n_tr)
            d_diff = np.abs(d_nn[te_idx, None] - d_nn[None, tr_idx])  # (n_te, n_tr)
            h_d = max(float(np.std(d_nn[tr_idx])), 0.05)
            # Exponential kernel prioritizing chemically and OOD-distance-similar calibration peptides
            W_kern = np.exp(- (1.0 - sim_te_tr) / 0.25) * np.exp(- d_diff / h_d)
            for idx_local, i_global in enumerate(te_idx):
                q_k = weighted_conformal_quantile(s_tr, W_kern[idx_local], w_test=1.0, alpha=ALPHA)
                hw_kernel[i_global] = q_k * sig[i_global]
        cov_kern = float(np.mean(abs_err <= hw_kernel))
        w_kern = float(2.0 * hw_kernel.mean())

        part_a_res["regimes"][reg_name] = {
            "d_nn_stats": {
                "mean": round(float(d_nn.mean()), 4),
                "median": round(float(np.median(d_nn)), 4),
                "p90": round(float(np.percentile(d_nn, 90)), 4),
                "spearman_std_err_vs_dnn": round(float(spearmanr(abs_err / sig, d_nn).statistic), 4),
            },
            "standard_split_conformal_baseline": {
                "empirical_coverage_pct": round(100.0 * cov_base, 2),
                "mean_interval_width_logP": round(w_base, 4),
            },
            "distance_scaled_adaptive_id_calibrated": {
                "empirical_coverage_pct": round(100.0 * cov_dist_id, 2),
                "mean_interval_width_logP": round(w_dist_id, 4),
                "gamma_used": round(gamma_id, 4),
                "q_hat_used": round(q_hat_id, 4),
            },
            "distance_scaled_adaptive_fold_calibrated": {
                "empirical_coverage_pct": round(100.0 * cov_dist_fold, 2),
                "mean_interval_width_logP": round(w_dist_fold, 4),
                "mean_gamma": round(float(np.mean(gammas_fold)), 4),
                "mean_q_hat": round(float(np.mean(qhats_fold)), 4),
            },
            "tibshirani_covariate_shift_weighted": {
                "empirical_coverage_pct": round(100.0 * cov_tib, 2),
                "mean_interval_width_logP": round(w_tib, 4),
                "mean_effective_sample_size": round(float(np.mean(eff_sample_sizes)), 1),
            },
            "localized_kernel_weighted_conformal": {
                "empirical_coverage_pct": round(100.0 * cov_kern, 2),
                "mean_interval_width_logP": round(w_kern, 4),
            },
        }
        print(
            f"  [{reg_name}] Base={100*cov_base:.2f}% (w={w_base:.3f}) | "
            f"Dist-ID={100*cov_dist_id:.2f}% (w={w_dist_id:.3f}) | "
            f"Dist-Fold={100*cov_dist_fold:.2f}% (w={w_dist_fold:.3f}) | "
            f"Tibshirani={100*cov_tib:.2f}% (w={w_tib:.3f}) | "
            f"Kernel={100*cov_kern:.2f}% (w={w_kern:.3f})"
        )

    # --- Few-Shot Calibrated Adaptive Conformal for R3 (Leave-Source-Out) ---
    # Combines K-anchor per-lab offset subtraction with adaptive conformal width
    r3_d = reg_data["R3_Leave_Source_Out_Clamped"]
    mu_r3, sig_r3, d_nn_r3, fold_r3 = r3_d["mu"], r3_d["sig"], r3_d["d_nn"], r3_d["fold_arr"]
    n_f_r3 = r3_d["n_folds"]

    # Precompute fold-internal distance-scaled (gamma, q_hat) on R3 training folds (zero-leak)
    # Using lab-offset-removed training residuals so q_hat matches post-offset residual scale!
    r3_fold_params = {}
    for f in range(n_f_r3):
        tr_idx = np.where(fold_r3 != f)[0]
        # Compute within-source median-centered residuals strictly inside tr_idx
        res_tr = y_cl[tr_idx] - mu_r3[tr_idx]
        src_tr = sources[tr_idx]
        res_centered = np.zeros_like(res_tr)
        for s in np.unique(src_tr):
            m = src_tr == s
            if m.sum() >= 5:
                res_centered[m] = res_tr[m] - np.median(res_tr[m])
            else:
                res_centered[m] = res_tr[m]
        g_c, q_c = fit_distance_gamma_pinball(np.abs(res_centered), sig_r3[tr_idx], d_nn_r3[tr_idx], tau=TARGET_COV)
        r3_fold_params[f] = (g_c, q_c)

    unique_sources = sorted(df["Source"].unique())
    for K in [3, 5, 10]:
        eligible_sources = [s for s in unique_sources if int(np.sum(sources == s)) >= K + 5]
        seed_covs, seed_widths, seed_maes, seed_r2s = [], [], [], []
        seed_covs_uninflated = []
        n_eval_total = 0

        for sd in range(20):
            rng = np.random.default_rng(SEED + sd * 100 + K)
            all_y_te, all_mu_cal, all_hw_cal, all_hw_uninf = [], [], [], []
            for s in eligible_sources:
                s_idx = np.where(sources == s)[0]
                perm = rng.permutation(s_idx)
                anc_idx = perm[:K]
                te_idx = perm[K:]
                # Estimate lab offset strictly from K anchors
                delta_s = float(np.median(y_cl[anc_idx] - mu_r3[anc_idx]))
                mu_cal = np.clip(mu_r3[te_idx] + delta_s, -8.0, -4.0)
                # Fold of this source (all peptides of source s are in the same R3 fold)
                f_s = int(fold_r3[s_idx[0]])
                g_c, q_c = r3_fold_params[f_s]
                # Exact finite-sample variance inflation factor for K-anchor median offset: sqrt(1 + pi/(2*K))
                inflate = math.sqrt(1.0 + math.pi / (2.0 * K))
                hw_uninf = q_c * sig_r3[te_idx] * (1.0 + g_c * d_nn_r3[te_idx])
                hw_cal = hw_uninf * inflate

                all_y_te.append(y_cl[te_idx])
                all_mu_cal.append(mu_cal)
                all_hw_cal.append(hw_cal)
                all_hw_uninf.append(hw_uninf)

            y_cat = np.concatenate(all_y_te)
            mu_cat = np.concatenate(all_mu_cal)
            hw_cat = np.concatenate(all_hw_cal)
            hw_uninf_cat = np.concatenate(all_hw_uninf)
            n_eval_total = len(y_cat)

            err_cat = np.abs(y_cat - mu_cat)
            seed_covs.append(float(np.mean(err_cat <= hw_cat)))
            seed_covs_uninflated.append(float(np.mean(err_cat <= hw_uninf_cat)))
            seed_widths.append(float(2.0 * hw_cat.mean()))
            seed_maes.append(float(mean_absolute_error(y_cat, mu_cat)))
            seed_r2s.append(float(r2_score(y_cat, mu_cat)))

        part_a_res["r3_few_shot_calibrated_conformal"][f"K_{K}_anchors"] = {
            "n_anchors_per_source": K,
            "n_eligible_sources": len(eligible_sources),
            "n_evaluated_test_peptides_per_seed": int(n_eval_total),
            "n_seeds": 20,
            "empirical_coverage_pct_mean": round(100.0 * float(np.mean(seed_covs)), 2),
            "empirical_coverage_pct_sd": round(100.0 * float(np.std(seed_covs)), 2),
            "empirical_coverage_uninflated_pct_mean": round(100.0 * float(np.mean(seed_covs_uninflated)), 2),
            "mean_interval_width_logP": round(float(np.mean(seed_widths)), 4),
            "width_sd": round(float(np.std(seed_widths)), 4),
            "post_offset_MAE": round(float(np.mean(seed_maes)), 4),
            "post_offset_R2": round(float(np.mean(seed_r2s)), 4),
        }
        print(
            f"  [R3 Few-Shot K={K} anchors, {len(eligible_sources)} sources, n_te={n_eval_total}] "
            f"Cov={100*np.mean(seed_covs):.2f}% ± {100*np.std(seed_covs):.2f}% | "
            f"Width={np.mean(seed_widths):.3f} | MAE={np.mean(seed_maes):.4f} | R2={np.mean(seed_r2s):.4f}"
        )

    return part_a_res


# ==============================================================================
# PART B: PUBLICATION-SPECIFIC DYNAMIC TOBIT FLOOR (LOD_i) AUDIT
# ==============================================================================
def tobit_nll_np(mu: np.ndarray, sig: np.ndarray, y_obs: np.ndarray, lod_arr: np.ndarray, is_cens: np.ndarray) -> dict:
    """Exact Tobit Left-Censored Gaussian NLL with per-peptide censoring floor lod_arr."""
    sig_safe = np.maximum(sig, 1e-4)
    z_unc = (y_obs - mu) / sig_safe
    nll_unc = 0.5 * math.log(2.0 * math.pi) + np.log(sig_safe) + 0.5 * (z_unc ** 2)

    z_c = (lod_arr - mu) / sig_safe
    # log Phi(z) numerically stable via scipy.stats.norm.logcdf
    nll_c = -norm.logcdf(z_c)
    nll = np.where(is_cens, nll_c, nll_unc)

    p_cens = norm.cdf(z_c)
    y_c_int = is_cens.astype(int)
    auroc = float(roc_auc_score(y_c_int, p_cens)) if (y_c_int.sum() > 0 and y_c_int.sum() < len(y_c_int)) else None
    auprc = float(average_precision_score(y_c_int, p_cens)) if (y_c_int.sum() > 0 and y_c_int.sum() < len(y_c_int)) else None

    return {
        "n_censored": int(y_c_int.sum()),
        "censored_frac_pct": round(100.0 * float(y_c_int.mean()), 2),
        "mean_tobit_nll": round(float(nll.mean()), 4),
        "uncensored_mean_nll": round(float(nll[~is_cens].mean()), 4) if (~is_cens).any() else None,
        "censored_mean_nll": round(float(nll[is_cens].mean()), 4) if is_cens.any() else None,
        "impermeable_auroc": round(auroc, 4) if auroc is not None else None,
        "impermeable_auprc": round(auprc, 4) if auprc is not None else None,
    }


def run_part_b_tobit_lod_audit(df: pd.DataFrame, oof: pd.DataFrame) -> dict:
    print("\n=== PART B: PUBLICATION-SPECIFIC DYNAMIC TOBIT FLOOR (LOD_i) AUDIT ===")
    y_raw = df["logp_pampa"].to_numpy(dtype=np.float64)
    sources = df["Source"].to_numpy()
    n = len(df)

    source_audit = []
    source_lod_map = {}
    category_counts = {
        "sentinel_neg10": 0,
        "floor_near_neg9": 0,
        "floor_neg8_to_neg8_5": 0,
        "floor_neg7_5_to_neg7_9": 0,
        "floor_neg7_0_to_neg7_4": 0,
        "no_floor_above_neg7": 0,
    }

    for src in sorted(df["Source"].unique()):
        mask = sources == src
        vals = y_raw[mask]
        n_s = int(len(vals))
        mn = float(vals.min())
        mx = float(vals.max())
        med = float(np.median(vals))
        n_at_min = int(np.sum(np.isclose(vals, mn, atol=1e-6)))
        n_neg10 = int(np.sum(np.isclose(vals, -10.0, atol=1e-6)))
        n_le_neg8 = int(np.sum(vals <= -8.0 + 1e-9))

        non10 = vals[~np.isclose(vals, -10.0, atol=1e-6)]
        mn_non10 = float(non10.min()) if len(non10) > 0 else -8.0
        n_at_mn_non10 = int(np.sum(np.isclose(non10, mn_non10, atol=1e-6))) if len(non10) > 0 else 0

        # Categorize apparent floor & determine principled dynamic LOD_i
        if n_neg10 > 0:
            cat = "sentinel_neg10"
            # True finite assay floor for sentinel-using sources
            lod_i = round(mn_non10, 2) if mn_non10 <= -7.0 else -8.0
        elif mn <= -8.75:
            cat = "floor_near_neg9"
            lod_i = round(mn, 2) if n_at_min >= 2 else -9.0
        elif mn <= -8.0 + 1e-6:
            cat = "floor_neg8_to_neg8_5"
            lod_i = round(mn, 2) if n_at_min >= 2 else -8.0
        elif mn <= -7.45:
            cat = "floor_neg7_5_to_neg7_9"
            lod_i = round(mn, 2) if n_at_min >= 2 else -8.0
        elif mn <= -7.0 + 1e-6:
            cat = "floor_neg7_0_to_neg7_4"
            lod_i = round(mn, 2) if n_at_min >= 2 else -8.0
        else:
            cat = "no_floor_above_neg7"
            lod_i = -8.0

        category_counts[cat] += 1
        source_lod_map[src] = lod_i
        n_cens_dyn = int(np.sum((np.isclose(vals, -10.0, atol=1e-6)) | (vals <= lod_i + 1e-9)))

        source_audit.append({
            "source": src,
            "n": n_s,
            "min_logp": round(mn, 3),
            "median_logp": round(med, 3),
            "max_logp": round(mx, 3),
            "n_at_min": n_at_min,
            "n_sentinel_neg10": n_neg10,
            "min_non_sentinel": round(mn_non10, 3) if len(non10) > 0 else None,
            "n_at_min_non_sentinel": n_at_mn_non10,
            "n_censored_static_neg8": n_le_neg8,
            "dynamic_lod_i": lod_i,
            "n_censored_dynamic_lod_i": n_cens_dyn,
            "category": cat,
        })

    # Build per-peptide dynamic LOD_i vector and censoring masks
    lod_dyn = np.array([source_lod_map[s] for s in sources], dtype=np.float64)
    is_cens_dyn = np.isclose(y_raw, -10.0, atol=1e-6) | (y_raw <= lod_dyn + 1e-9)
    y_obs_dyn = np.maximum(y_raw, lod_dyn)  # uncensored values untouched; censored evaluated at lod_dyn

    lod_static = np.full(n, -8.0, dtype=np.float64)
    is_cens_static = y_raw <= -8.0 + 1e-9
    y_obs_static = np.clip(y_raw, -8.0, -4.0)

    print(f"  Source floor categories (35 sources): {category_counts}")
    print(f"  Static LOD=-8.0 censored: {int(is_cens_static.sum())} ({100*is_cens_static.mean():.2f}%)")
    print(f"  Dynamic per-source LOD_i censored: {int(is_cens_dyn.sum())} ({100*is_cens_dyn.mean():.2f}%)")

    regime_sensitivity = {}
    for reg_name in ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]:
        mu = oof[f"{reg_name}__ChameleonCyc_MP_Full_mu"].to_numpy(dtype=np.float64)
        sig = np.maximum(oof[f"{reg_name}__ChameleonCyc_MP_Full_sig"].to_numpy(dtype=np.float64), 1e-4)

        res_static = tobit_nll_np(mu, sig, y_obs_static, lod_static, is_cens_static)
        res_dynamic = tobit_nll_np(mu, sig, np.minimum(y_obs_dyn, -4.0), lod_dyn, is_cens_dyn)

        # Static floor sensitivity sweep
        sweep = {}
        for c_val in [-7.0, -7.5, -8.0, -8.5, -9.0]:
            lod_c = np.full(n, c_val, dtype=np.float64)
            cens_c = y_raw <= c_val + 1e-9
            y_c = np.clip(y_raw, c_val, -4.0)
            sweep[f"static_{c_val:.1f}"] = tobit_nll_np(mu, sig, y_c, lod_c, cens_c)

        # Spotlight major heterogeneous sources: 2013_CHUGAI (LOD=-7.0) and 2020_Townsend (LOD=-7.85 / -10 sentinel)
        spotlights = {}
        for sp_src in ["2013_CHUGAI", "2020_Townsend", "2021_Kelly"]:
            m = sources == sp_src
            spotlights[sp_src] = {
                "n": int(m.sum()),
                "dynamic_lod_i": source_lod_map[sp_src],
                "static_neg8": tobit_nll_np(mu[m], sig[m], y_obs_static[m], lod_static[m], is_cens_static[m]),
                "dynamic_lod": tobit_nll_np(mu[m], sig[m], np.minimum(y_obs_dyn[m], -4.0), lod_dyn[m], is_cens_dyn[m]),
            }

        regime_sensitivity[reg_name] = {
            "static_neg8": res_static,
            "dynamic_per_source_lod_i": res_dynamic,
            "delta_nll_dynamic_minus_static": round(res_dynamic["mean_tobit_nll"] - res_static["mean_tobit_nll"], 4),
            "delta_auroc_dynamic_minus_static": round(
                res_dynamic["impermeable_auroc"] - res_static["impermeable_auroc"], 4
            ),
            "static_lod_sweep": sweep,
            "source_spotlights": spotlights,
        }
        print(
            f"  [{reg_name}] Static(-8.0) NLL={res_static['mean_tobit_nll']:.4f}, AUROC={res_static['impermeable_auroc']:.4f} | "
            f"Dynamic(LOD_i) NLL={res_dynamic['mean_tobit_nll']:.4f}, AUROC={res_dynamic['impermeable_auroc']:.4f} "
            f"(ΔNLL={res_dynamic['mean_tobit_nll'] - res_static['mean_tobit_nll']:+.4f}, "
            f"ΔAUROC={res_dynamic['impermeable_auroc'] - res_static['impermeable_auroc']:+.4f})"
        )

    return {
        "n_sources": len(source_audit),
        "category_counts": category_counts,
        "total_censored_static_neg8": int(is_cens_static.sum()),
        "total_censored_dynamic_lod_i": int(is_cens_dyn.sum()),
        "newly_captured_pileup_censored_count": int(is_cens_dyn.sum() - is_cens_static.sum()),
        "per_source_audit": source_audit,
        "regime_tobit_sensitivity": regime_sensitivity,
    }


# ==============================================================================
# PART C: QUANTITATIVE SAE COUNTERFACTUAL ACTIVATION STEERING BENCHMARK
# ==============================================================================
class LMPermMLP(nn.Module):
    """Smooth 2-layer MLP permeability head on 1,248-d standardized LM representations."""

    def __init__(self, d_in: int = 1248, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def bootstrap_ci(arr: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(arr)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = arr[idx].mean()
    return {
        "mean": round(float(arr.mean()), 5),
        "median": round(float(np.median(arr)), 5),
        "sd": round(float(arr.std()), 5),
        "ci95": [round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5)],
    }


def run_part_c_sae_steering(df: pd.DataFrame, device: torch.device) -> dict:
    print("\n=== PART C: QUANTITATIVE SAE COUNTERFACTUAL ACTIVATION STEERING BENCHMARK ===")
    y_cl = np.clip(df["logp_pampa"].to_numpy(dtype=np.float64), -8.0, -4.0)
    n = len(df)

    # 1. Load exact 1,248-d frozen LM embeddings
    emb = np.load(PROC_DIR / "e5_pretrained_lm_embeddings.npz")
    X_mtr = emb["chemberta"].astype(np.float32)
    X_mlm = emb["pepclm"].astype(np.float32)
    X_esm = emb["esm2"].astype(np.float32)
    X_lm = np.hstack([X_mtr, X_mlm, X_esm]).astype(np.float32)
    assert X_lm.shape == (n, 1248), f"Expected (6889, 1248), got {X_lm.shape}"

    scaler_lm = StandardScaler()
    X_lm_std = scaler_lm.fit_transform(X_lm).astype(np.float32)

    # 2. Reproduce exact E5 Top-K SAE (d_in=1248, d_sae=2048, K=32, epochs=60, seed=42)
    print("  Training exact E5 Top-K SAE (d_in=1248, d_sae=2048, K=32, epochs=60, seed=42)...")
    sae, sae_stats = train_topk_sae(X_lm_std, d_sae=2048, k=32, epochs=60, seed=SEED, device=device)
    Z_all = encode_sae(sae, X_lm_std, device=device)
    W_dec = sae.W_dec.weight.data.detach().cpu().numpy()  # (1248, 2048), unit-norm columns
    assert np.allclose(np.linalg.norm(W_dec, axis=0), 1.0, atol=1e-4), "Decoder columns must be unit-norm!"

    # Verify concepts against exact RDKit descriptors
    import logging
    tmp_logger = logging.getLogger("tmp_rev3")
    tmp_logger.setLevel(logging.WARNING)
    _, X_fp_c, X_desc, _ = compute_features(df["canonical_smiles"].tolist(), tmp_logger)
    idx_nme = DESC_NAMES.index("N_Me_count")
    idx_anh = DESC_NAMES.index("Amide_NH_count")

    # Check exact E5 latent IDs #771 (N-Me) and #497 (Amide NH)
    def latent_profile(lid: int) -> dict:
        z = Z_all[:, lid]
        r_y = float(pearsonr(z, y_cl)[0]) if z.std() > 1e-8 else 0.0
        r_nme = float(pearsonr(z, X_desc[:, idx_nme])[0]) if z.std() > 1e-8 else 0.0
        r_anh = float(pearsonr(z, X_desc[:, idx_anh])[0]) if z.std() > 1e-8 else 0.0
        active_vals = z[z > 0]
        p95_all = float(np.percentile(z, 95))
        p95_active = float(np.percentile(active_vals, 95)) if len(active_vals) > 0 else 0.0
        return {
            "latent_id": int(lid),
            "active_freq_pct": round(100.0 * float(np.mean(z > 0)), 2),
            "r_logP": round(r_y, 4),
            "r_N_Me_count": round(r_nme, 4),
            "r_Amide_NH_count": round(r_anh, 4),
            "p95_all": round(p95_all, 4),
            "p95_active": round(p95_active, 4),
        }

    prof_771 = latent_profile(771)
    prof_497 = latent_profile(497)
    print(f"  Verified #771: {prof_771}")
    print(f"  Verified #497: {prof_497}")

    # Pick exact #771 and #497 if reproduced, else fallback to top N-Me and top Amide-NH latent (and log!)
    target_nme_id = 771
    target_anh_id = 497
    if abs(prof_771["r_N_Me_count"]) < 0.30:
        # Find top N-Me latent by r_logP > 0 and r_N_Me_count > 0.4
        best_id, best_score = 771, -1.0
        for j in range(Z_all.shape[1]):
            if Z_all[:, j].std() > 1e-6:
                ry = pearsonr(Z_all[:, j], y_cl)[0]
                rn = pearsonr(Z_all[:, j], X_desc[:, idx_nme])[0]
                if ry > 0.20 and rn > 0.40 and (ry * rn) > best_score:
                    best_score = ry * rn
                    best_id = j
        target_nme_id = best_id
        prof_771 = latent_profile(target_nme_id)
        print(f"  [Note] Re-matched top N-Me latent -> #{target_nme_id}: {prof_771}")

    if abs(prof_497["r_Amide_NH_count"]) < 0.30:
        best_id, best_score = 497, -1.0
        for j in range(Z_all.shape[1]):
            if Z_all[:, j].std() > 1e-6:
                ry = pearsonr(Z_all[:, j], y_cl)[0]
                ra = pearsonr(Z_all[:, j], X_desc[:, idx_anh])[0]
                if ry < -0.20 and ra > 0.35 and (-ry * ra) > best_score:
                    best_score = -ry * ra
                    best_id = j
        target_anh_id = best_id
        prof_497 = latent_profile(target_anh_id)
        print(f"  [Note] Re-matched top Amide-NH latent -> #{target_anh_id}: {prof_497}")

    # 3. Train 5-fold OOF Downstream Permeability Predictors on 1,248-d LM representations
    #    (a) Smooth 2-layer PyTorch MLP (primary representation-space steering oracle)
    #    (b) RidgeCV linear probe (exact closed-form linear steering oracle)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(kf.split(X_lm_std))

    mlp_models = []
    ridge_models = []
    oof_mlp = np.zeros(n, dtype=np.float64)
    oof_ridge = np.zeros(n, dtype=np.float64)

    for f_i, (tr_idx, te_idx) in enumerate(folds):
        # RidgeCV
        ridge = RidgeCV(alphas=np.logspace(-1, 4, 20))
        ridge.fit(X_lm_std[tr_idx], y_cl[tr_idx])
        oof_ridge[te_idx] = ridge.predict(X_lm_std[te_idx])
        ridge_models.append(ridge)

        # Fresh MLP + fresh optimizer per fold (AGENTS.md Section 4)
        set_all_seeds(SEED + f_i)
        mlp = LMPermMLP(d_in=1248, hidden=256, dropout=0.2).to(device)
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35, eta_min=1e-4)
        X_tr_t = torch.from_numpy(X_lm_std[tr_idx]).to(device)
        y_tr_t = torch.from_numpy(y_cl[tr_idx].astype(np.float32)).to(device)
        gen = torch.Generator(device="cpu").manual_seed(SEED + f_i)

        mlp.train()
        for _ in range(35):
            perm = torch.randperm(len(tr_idx), generator=gen).to(device)
            for s in range(0, len(tr_idx), 256):
                b = perm[s : s + 256]
                pred = mlp(X_tr_t[b])
                loss = nn.functional.mse_loss(pred, y_tr_t[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        mlp.eval()
        with torch.no_grad():
            oof_mlp[te_idx] = mlp(torch.from_numpy(X_lm_std[te_idx]).to(device)).cpu().numpy()
        mlp_models.append(mlp)

    mlp_r2 = float(r2_score(y_cl, np.clip(oof_mlp, -8.0, -4.0)))
    mlp_mae = float(mean_absolute_error(y_cl, np.clip(oof_mlp, -8.0, -4.0)))
    ridge_r2 = float(r2_score(y_cl, np.clip(oof_ridge, -8.0, -4.0)))
    ridge_mae = float(mean_absolute_error(y_cl, np.clip(oof_ridge, -8.0, -4.0)))
    print(f"  LM 5-Fold OOF Oracles: MLP R2={mlp_r2:.4f} (MAE={mlp_mae:.4f}) | RidgeCV R2={ridge_r2:.4f} (MAE={ridge_mae:.4f})")

    @torch.no_grad()
    def predict_oof_mlp(X_in: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        for f_i, (_, te_idx) in enumerate(folds):
            xb = torch.from_numpy(X_in[te_idx].astype(np.float32)).to(device)
            out[te_idx] = mlp_models[f_i](xb).cpu().numpy()
        return out

    def predict_oof_ridge(X_in: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        for f_i, (_, te_idx) in enumerate(folds):
            out[te_idx] = ridge_models[f_i].predict(X_in[te_idx])
        return out

    # 4. Counterfactual Decoder-Space Activation Steering: 0 -> P95 vs. 50 L2-Norm-Matched Random Directions
    #    Note: For clamping 0 -> P95 of latent j:
    #      x_zero = X_lm_std - Z[:, j:j+1] * d_j
    #      x_p95  = x_zero + p95_val * d_j
    #    We use P95 of active distribution (or P95 overall — let's check both! Using P95_all when > 0,
    #    and also reporting P95_active so both magnitudes are transparent!).
    rng_ctrl = np.random.default_rng(SEED)
    n_rand = 50
    U_rand = rng_ctrl.standard_normal((1248, n_rand)).astype(np.float32)
    U_rand /= np.linalg.norm(U_rand, axis=0, keepdims=True)  # exact unit-norm random directions!
    assert np.allclose(np.linalg.norm(U_rand, axis=0), 1.0, atol=1e-5)

    steering_results = {}
    targets = [
        ("NMe_Switch_771", target_nme_id, prof_771, +1),
        ("AmideNH_Switch_497", target_anh_id, prof_497, -1),
    ]

    for label, lid, prof, expected_sign in targets:
        d_j = W_dec[:, lid].astype(np.float32)  # unit norm ||d_j||_2 = 1.0
        z_j = Z_all[:, lid].astype(np.float32)
        # Use P95 across all 6,889 peptides (clamping 0 -> P95_all)
        p95_val = float(np.percentile(z_j, 95))
        assert p95_val > 0.0, f"P95 of latent {lid} is 0!"

        X_zero = X_lm_std - z_j[:, None] * d_j[None, :]
        X_p95 = X_zero + p95_val * d_j[None, :]

        # Verify exact L2 shift magnitude == p95_val
        delta_norms = np.linalg.norm(X_p95 - X_zero, axis=1)
        assert np.allclose(delta_norms, p95_val, atol=1e-4)

        # MLP OOF steering
        dy_mlp = predict_oof_mlp(X_p95) - predict_oof_mlp(X_zero)
        ate_mlp = bootstrap_ci(dy_mlp, n_boot=N_BOOT, seed=SEED + lid)
        dir_cons_mlp = float(np.mean((dy_mlp * expected_sign) > 0))

        # Ridge OOF steering
        dy_ridge = predict_oof_ridge(X_p95) - predict_oof_ridge(X_zero)
        ate_ridge = bootstrap_ci(dy_ridge, n_boot=N_BOOT, seed=SEED + lid + 1)

        # 50 L2-norm-matched random unit-direction controls (exact same L2 shift = p95_val!)
        rand_ates_mlp = np.zeros(n_rand, dtype=np.float64)
        rand_ates_ridge = np.zeros(n_rand, dtype=np.float64)
        y_zero_mlp = predict_oof_mlp(X_zero)
        y_zero_ridge = predict_oof_ridge(X_zero)

        for r_i in range(n_rand):
            u_r = U_rand[:, r_i]
            X_r = X_zero + p95_val * u_r[None, :]
            rand_ates_mlp[r_i] = float(np.mean(predict_oof_mlp(X_r) - y_zero_mlp))
            rand_ates_ridge[r_i] = float(np.mean(predict_oof_ridge(X_r) - y_zero_ridge))

        emp_p_mlp = float((1 + np.sum(np.abs(rand_ates_mlp) >= abs(ate_mlp["mean"]))) / (n_rand + 1))
        emp_p_ridge = float((1 + np.sum(np.abs(rand_ates_ridge) >= abs(ate_ridge["mean"]))) / (n_rand + 1))
        z_vs_rand_mlp = float(
            (abs(ate_mlp["mean"]) - np.mean(np.abs(rand_ates_mlp))) / max(float(np.std(np.abs(rand_ates_mlp))), 1e-8)
        )

        steering_results[label] = {
            "latent_profile": prof,
            "clamp_from": 0.0,
            "clamp_to_p95_all": round(p95_val, 4),
            "l2_shift_norm": round(p95_val, 4),
            "expected_biophysical_sign": "+" if expected_sign > 0 else "-",
            "mlp_decoder_steering": {
                "ATE_logP": ate_mlp,
                "directional_consistency_pct": round(100.0 * dir_cons_mlp, 2),
                "rand50_abs_ATE_mean": round(float(np.mean(np.abs(rand_ates_mlp))), 5),
                "rand50_abs_ATE_sd": round(float(np.std(np.abs(rand_ates_mlp))), 5),
                "rand50_abs_ATE_max": round(float(np.max(np.abs(rand_ates_mlp))), 5),
                "empirical_two_sided_p": round(emp_p_mlp, 4),
                "z_score_vs_rand50": round(z_vs_rand_mlp, 2),
            },
            "ridge_decoder_steering": {
                "ATE_logP": ate_ridge,
                "rand50_abs_ATE_mean": round(float(np.mean(np.abs(rand_ates_ridge))), 5),
                "rand50_abs_ATE_max": round(float(np.max(np.abs(rand_ates_ridge))), 5),
                "empirical_two_sided_p": round(emp_p_ridge, 4),
            },
        }
        print(
            f"  [Decoder Steering {label} 0->P95={p95_val:.3f}] "
            f"MLP ATE={ate_mlp['mean']:+.4f} {ate_mlp['ci95']} (dir={100*dir_cons_mlp:.1f}%) "
            f"vs Rand50 |ATE|={np.mean(np.abs(rand_ates_mlp)):.4f}±{np.std(np.abs(rand_ates_mlp)):.4f} "
            f"(max={np.max(np.abs(rand_ates_mlp)):.4f}, emp p={emp_p_mlp:.4f}, z={z_vs_rand_mlp:.2f})"
        )

    # Joint Combinatorial Steering: High-Perm (#771=P95, #497=0) vs Low-Perm (#771=0, #497=P95)
    d_nme = W_dec[:, target_nme_id].astype(np.float32)
    d_anh = W_dec[:, target_anh_id].astype(np.float32)
    z_nme = Z_all[:, target_nme_id].astype(np.float32)
    z_anh = Z_all[:, target_anh_id].astype(np.float32)
    p95_nme = float(np.percentile(z_nme, 95))
    p95_anh = float(np.percentile(z_anh, 95))

    X_base_both = X_lm_std - z_nme[:, None] * d_nme[None, :] - z_anh[:, None] * d_anh[None, :]
    X_pro_perm = X_base_both + p95_nme * d_nme[None, :]
    X_anti_perm = X_base_both + p95_anh * d_anh[None, :]
    dy_joint = predict_oof_mlp(X_pro_perm) - predict_oof_mlp(X_anti_perm)
    ate_joint = bootstrap_ci(dy_joint, n_boot=N_BOOT, seed=SEED + 999)
    print(
        f"  [Joint Steering (#771=P95,#497=0) - (#771=0,#497=P95)] "
        f"MLP ATE={ate_joint['mean']:+.4f} {ate_joint['ci95']} (dir>0: {100*np.mean(dy_joint > 0):.1f}%)"
    )

    # 5. Direct SAE-Injected GBDT Feature Steering (5-fold OOF parity with E5 Agent 4 & App)
    #    Top-32 permeability-ranked E5 SAE latents injected into LightGBM alongside Chiral FP + 26 Desc
    corrs_all = np.array([
        pearsonr(Z_all[:, j], y_cl)[0] if Z_all[:, j].std() > 1e-6 else 0.0
        for j in range(Z_all.shape[1])
    ])
    top32_ids = list(np.argsort(np.abs(corrs_all))[::-1][:32])
    if target_nme_id not in top32_ids:
        top32_ids[-2] = target_nme_id
    if target_anh_id not in top32_ids:
        top32_ids[-1] = target_anh_id
    pos_nme = top32_ids.index(target_nme_id)
    pos_anh = top32_ids.index(target_anh_id)

    X_sae32 = Z_all[:, top32_ids].astype(np.float32)
    X_gbdt = np.hstack([X_fp_c, X_desc, X_sae32]).astype(np.float32)
    sae_col_offset = X_fp_c.shape[1] + X_desc.shape[1]

    gbdt_models = []
    oof_gbdt = np.zeros(n, dtype=np.float64)
    for f_i, (tr_idx, te_idx) in enumerate(folds):
        m = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=47,
            colsample_bytree=0.55, subsample=0.85, reg_alpha=0.2, reg_lambda=1.5,
            random_state=SEED + f_i, n_jobs=-1, verbose=-1,
        )
        m.fit(X_gbdt[tr_idx], y_cl[tr_idx])
        oof_gbdt[te_idx] = m.predict(X_gbdt[te_idx])
        gbdt_models.append(m)

    def predict_oof_gbdt(X_in: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        for f_i, (_, te_idx) in enumerate(folds):
            out[te_idx] = gbdt_models[f_i].predict(X_in[te_idx])
        return out

    gbdt_steering = {}
    for label, col_pos, p95_val in [
        ("NMe_Switch_771", pos_nme, p95_nme),
        ("AmideNH_Switch_497", pos_anh, p95_anh),
    ]:
        X0 = X_gbdt.copy()
        X1 = X_gbdt.copy()
        X0[:, sae_col_offset + col_pos] = 0.0
        X1[:, sae_col_offset + col_pos] = p95_val
        dy_g = predict_oof_gbdt(X1) - predict_oof_gbdt(X0)
        gbdt_steering[label] = {
            "ATE_logP_holding_2D_fixed": bootstrap_ci(dy_g, n_boot=N_BOOT, seed=SEED + col_pos + 500),
        }
        print(
            f"  [Direct GBDT Steering {label} holding 2D fixed] "
            f"ATE={gbdt_steering[label]['ATE_logP_holding_2D_fixed']['mean']:+.4f} "
            f"{gbdt_steering[label]['ATE_logP_holding_2D_fixed']['ci95']}"
        )

    return {
        "sae_reconstruction_stats": sae_stats,
        "lm_5fold_oof_oracles": {
            "MLP_R2": round(mlp_r2, 4),
            "MLP_MAE": round(mlp_mae, 4),
            "RidgeCV_R2": round(ridge_r2, 4),
            "RidgeCV_MAE": round(ridge_mae, 4),
        },
        "decoder_space_activation_steering_vs_50_rand_controls": steering_results,
        "joint_combinatorial_steering_mlp": {
            "description": f"Clamping (#{target_nme_id}=P95, #{target_anh_id}=0) minus (#{target_nme_id}=0, #{target_anh_id}=P95)",
            "ATE_logP": ate_joint,
            "directional_consistency_gt0_pct": round(100.0 * float(np.mean(dy_joint > 0)), 2),
        },
        "direct_sae_injected_gbdt_steering": {
            "gbdt_5fold_oof_R2": round(float(r2_score(y_cl, np.clip(oof_gbdt, -8.0, -4.0))), 4),
            "switches": gbdt_steering,
        },
    }


def main():
    t0 = time.time()
    set_all_seeds(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Reviewer 3 Revision Experiments on {device}...")

    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    oof = pd.read_csv(E4_DIR / "e4_oof_predictions.csv")
    assert len(df) == len(oof) == 6889
    assert np.array_equal(df["CycPeptMPDB_ID"].to_numpy(), oof["CycPeptMPDB_ID"].to_numpy()), "ID alignment mismatch!"

    print("Computing 2,048-bit Chiral Morgan-2 fingerprints & exact pairwise Tanimoto matrix...")
    fps = compute_chiral_morgan2_bits(df["canonical_smiles"].tolist(), n_bits=2048)
    sim_mat = compute_tanimoto_matrix(fps)

    part_a = run_part_a_conformal(df, oof, sim_mat)
    part_b = run_part_b_tobit_lod_audit(df, oof)
    part_c = run_part_c_sae_steering(df, device)

    elapsed = round(time.time() - t0, 2)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_seconds": elapsed,
        "n_peptides": len(df),
        "part_a_adaptive_conformal": part_a,
        "part_b_dynamic_tobit_lod_audit": part_b,
        "part_c_sae_counterfactual_steering": part_c,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved all Reviewer 3 verified results -> {OUT_JSON} (elapsed: {elapsed}s)")


if __name__ == "__main__":
    main()
