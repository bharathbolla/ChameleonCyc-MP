#!/usr/bin/env python3
"""
Reviewer 2 Specialist Experiments — Zero-Leakage Verification Suite:
  Part A: Few-Shot Lab Calibration Protocol (Regime R3, Leave-Source-Out)
          Evaluates k in [0, 1, 2, 3, 5, 10] anchor peptides per unseen lab (n >= 15)
          across 100 deterministic random trials with zero anchor leakage.
          Compares median offset, mean offset, and 2-param affine calibration (k >= 5)
          on both E2+SAE32 LGBM (R3 R2 = -0.1179) and Chiral 2D LGBM (R3 R2 = -0.1514).

  Part B: Non-Linear Embedding Compression Control vs. Linear PCA-64 (R1, R2, R3)
          Strictly inside-fold benchmark pairing LightGBM + Chiral 2D with:
            (i)   Linear PCA-64
            (ii)  KernelPCA (RBF, 64-d)
            (iii) PyTorch Non-Linear MLP Autoencoder (64-d bottleneck, fresh weights/optimizer per fold)
          Evaluated on both ESM-2 35M (480-d) and Concat All-3 LMs (1,248-d), with
          2,000-replicate stratified paired bootstrap ΔR2 and two-sided p-values vs. Linear PCA-64.

Outputs:
  - results/rev_experiments/rev2_fewshot_and_nonlinear.json
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.decomposition import KernelPCA, PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Relative-path resolution
SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from e2_refine_r2_and_baselines import (
    compute_features,
    compute_metrics,
    paired_bootstrap_delta,
)

SEED = 42
N_BOOT = 2000
N_TRIALS_FEWSHOT = 100
MIN_SOURCE_N = 15
N_JOBS = min(8, max(1, (os.cpu_count() or 4) // 2))

PROC_DIR = ROOT / "data" / "processed"
E2_DIR = ROOT / "results" / "e2"
E5_DIR = ROOT / "results" / "e5"
OUT_DIR = ROOT / "results" / "rev_experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("Rev2_FewShot_NonLinear")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def summarize_trials(vals: np.ndarray) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "sd": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
    }


def run_part_a_fewshot_calibration(
    df: pd.DataFrame,
    y_clamped: np.ndarray,
    logger: logging.Logger,
) -> dict:
    """
    Part A: Few-Shot Lab Calibration Protocol on Regime R3 (Leave-Source-Out).
    Strictly samples k anchors from each unseen lab (n >= 15) and evaluates ONLY
    on the remaining (n - k) held-out peptides of that lab across 100 trials.
    """
    logger.info("=== PART A: FEW-SHOT LAB CALIBRATION PROTOCOL (REGIME R3) ===")

    oof_sae = pd.read_csv(E5_DIR / "agent4_sae_oof.csv")
    oof_e2 = pd.read_csv(E2_DIR / "e2_oof_predictions.csv")

    assert len(oof_sae) == len(df) == len(oof_e2), "OOF length mismatch"
    assert (oof_sae["CycPeptMPDB_ID"].to_numpy() == df["CycPeptMPDB_ID"].to_numpy()).all(), "SAE ID mismatch"
    assert (oof_e2["CycPeptMPDB_ID"].to_numpy() == df["CycPeptMPDB_ID"].to_numpy()).all(), "E2 ID mismatch"
    assert np.allclose(oof_sae["y_clamped"].to_numpy(dtype=np.float64), y_clamped, atol=1e-6), "y_clamped mismatch"

    sources = df["Source"].astype(str).to_numpy()
    vc = pd.Series(sources).value_counts()
    eligible_sources = sorted(vc[vc >= MIN_SOURCE_N].index.tolist())
    source_to_idx = {s: np.where(sources == s)[0] for s in eligible_sources}
    n_eligible_peptides = int(sum(len(v) for v in source_to_idx.values()))

    logger.info(
        f"Eligible R3 sources (n >= {MIN_SOURCE_N}): {len(eligible_sources)} sources, "
        f"{n_eligible_peptides}/{len(df)} peptides ({100.0 * n_eligible_peptides / len(df):.2f}%)"
    )

    models = {
        "E2_plus_SAE32_LGBM": oof_sae["R3_Leave_Source_Out_Clamped__E2_plus_SAE32_LGBM"].to_numpy(dtype=np.float64),
        "LGBM_Chiral_PhysChem": oof_e2["R3_Leave_Source_Out_Clamped__LGBM_Chiral_PhysChem"].to_numpy(dtype=np.float64),
    }

    k_values = [0, 1, 2, 3, 5, 10]
    out_a = {
        "min_source_n": MIN_SOURCE_N,
        "n_eligible_sources": len(eligible_sources),
        "n_eligible_peptides": n_eligible_peptides,
        "n_total_peptides": int(len(df)),
        "eligible_source_sizes": {s: int(len(source_to_idx[s])) for s in eligible_sources},
        "n_trials": N_TRIALS_FEWSHOT,
        "k_values": k_values,
        "models": {},
    }

    for model_name, y_pred in models.items():
        all_metrics_k0 = compute_metrics(y_clamped, y_pred)
        elig_mask = np.isin(sources, eligible_sources)
        elig_metrics_k0 = compute_metrics(y_clamped[elig_mask], y_pred[elig_mask])
        logger.info(
            f"  [{model_name}] Zero-shot All (n={len(df)}): R2={all_metrics_k0['R2']:.4f}, "
            f"MAE={all_metrics_k0['MAE']:.4f}, RMSE={all_metrics_k0['RMSE']:.4f}, rho={all_metrics_k0['Spearman']:.4f}"
        )
        logger.info(
            f"  [{model_name}] Zero-shot Eligible (n={n_eligible_peptides}): R2={elig_metrics_k0['R2']:.4f}, "
            f"MAE={elig_metrics_k0['MAE']:.4f}, RMSE={elig_metrics_k0['RMSE']:.4f}, rho={elig_metrics_k0['Spearman']:.4f}"
        )

        methods_res = {
            "median_offset": {},
            "mean_offset": {},
            "affine_ols": {},
            "affine_ridge_shrunk": {},
        }

        # Track per-source k=5 median diagnostics for the top labs
        per_source_k5_r2 = {s: [] for s in eligible_sources}
        per_source_k5_mae = {s: [] for s in eligible_sources}
        per_source_k5_bhat = {s: [] for s in eligible_sources}

        for k in k_values:
            trial_metrics = {
                m: {"R2": [], "MAE": [], "RMSE": [], "Spearman": [], "R": []}
                for m in methods_res
            }
            n_eval_k = n_eligible_peptides - k * len(eligible_sources)

            for trial in range(N_TRIALS_FEWSHOT):
                rng = np.random.default_rng(SEED * 1000 + k * 1000 + trial)

                y_true_pool = []
                preds_pool = {m: [] for m in methods_res}

                for s in eligible_sources:
                    idx_s = source_to_idx[s]
                    perm = rng.permutation(idx_s)
                    anc = perm[:k]
                    rem = perm[k:]
                    # Strict zero-leakage assertion on first trial of each k
                    if trial == 0:
                        assert len(anc) == k and len(rem) == len(idx_s) - k
                        assert len(np.intersect1d(anc, rem)) == 0, "Anchor leakage detected!"

                    yt_rem = y_clamped[rem]
                    yp_rem = y_pred[rem]
                    y_true_pool.append(yt_rem)

                    if k == 0:
                        preds_pool["median_offset"].append(yp_rem)
                        preds_pool["mean_offset"].append(yp_rem)
                    else:
                        resid_anc = y_clamped[anc] - y_pred[anc]
                        b_med = float(np.median(resid_anc))
                        b_mean = float(np.mean(resid_anc))

                        yp_med = yp_rem + b_med
                        yp_mean = yp_rem + b_mean
                        preds_pool["median_offset"].append(yp_med)
                        preds_pool["mean_offset"].append(yp_mean)

                        if k == 5:
                            per_source_k5_mae[s].append(float(mean_absolute_error(yt_rem, yp_med)))
                            per_source_k5_bhat[s].append(b_med)
                            if np.var(yt_rem) > 1e-12:
                                per_source_k5_r2[s].append(float(r2_score(yt_rem, yp_med)))

                        if k >= 5:
                            yp_anc = y_pred[anc]
                            yt_anc = y_clamped[anc]
                            if np.std(yp_anc) > 1e-8:
                                # Unregularized 2-param OLS affine: y_cal = a * y_pred + b
                                slope_ols, intercept_ols = np.polyfit(yp_anc, yt_anc, 1)
                                yp_ols = slope_ols * yp_rem + intercept_ols

                                # Ridge-shrunk 2-param affine toward slope=1:
                                # resid = (a - 1) * (yp - mean_yp) + b_mean
                                xc = yp_anc - np.mean(yp_anc)
                                rc = resid_anc - b_mean
                                delta_slope = float(np.dot(xc, rc) / (np.dot(xc, xc) + 5.0))
                                slope_ridge = 1.0 + delta_slope
                                intercept_ridge = b_mean - delta_slope * float(np.mean(yp_anc))
                                yp_ridge = slope_ridge * yp_rem + intercept_ridge
                            else:
                                yp_ols = yp_mean
                                yp_ridge = yp_mean
                            preds_pool["affine_ols"].append(yp_ols)
                            preds_pool["affine_ridge_shrunk"].append(yp_ridge)

                yt_all = np.concatenate(y_true_pool)
                assert len(yt_all) == n_eval_k

                active_methods = ["median_offset", "mean_offset"] + (
                    ["affine_ols", "affine_ridge_shrunk"] if k >= 5 else []
                )
                for m in active_methods:
                    yp_all = np.concatenate(preds_pool[m])
                    met = compute_metrics(yt_all, yp_all)
                    for key in ("R2", "MAE", "RMSE", "Spearman", "R"):
                        trial_metrics[m][key].append(met[key])

            active_methods = ["median_offset", "mean_offset"] + (
                ["affine_ols", "affine_ridge_shrunk"] if k >= 5 else []
            )
            for m in active_methods:
                summary = {
                    "k": k,
                    "n_heldout_peptides": n_eval_k,
                    "R2": summarize_trials(trial_metrics[m]["R2"]),
                    "MAE": summarize_trials(trial_metrics[m]["MAE"]),
                    "RMSE": summarize_trials(trial_metrics[m]["RMSE"]),
                    "Spearman": summarize_trials(trial_metrics[m]["Spearman"]),
                    "R": summarize_trials(trial_metrics[m]["R"]),
                }
                if k > 0:
                    d_r2 = np.array(trial_metrics[m]["R2"]) - elig_metrics_k0["R2"]
                    d_mae = np.array(trial_metrics[m]["MAE"]) - elig_metrics_k0["MAE"]
                    d_rmse = np.array(trial_metrics[m]["RMSE"]) - elig_metrics_k0["RMSE"]
                    d_rho = np.array(trial_metrics[m]["Spearman"]) - elig_metrics_k0["Spearman"]
                    summary["delta_vs_k0_eligible"] = {
                        "R2": summarize_trials(d_r2),
                        "MAE": summarize_trials(d_mae),
                        "RMSE": summarize_trials(d_rmse),
                        "Spearman": summarize_trials(d_rho),
                    }
                methods_res[m][f"k={k}"] = summary

            med_s = methods_res["median_offset"][f"k={k}"]
            mean_s = methods_res["mean_offset"][f"k={k}"]
            msg = (
                f"  [{model_name}] k={k:2d} (n_rem={n_eval_k}): "
                f"Median R2={med_s['R2']['mean']:.4f} [{med_s['R2']['ci95_low']:.4f}, {med_s['R2']['ci95_high']:.4f}], "
                f"MAE={med_s['MAE']['mean']:.4f}, rho={med_s['Spearman']['mean']:.4f} | "
                f"Mean R2={mean_s['R2']['mean']:.4f}"
            )
            if k >= 5:
                ols_s = methods_res["affine_ols"][f"k={k}"]
                rid_s = methods_res["affine_ridge_shrunk"][f"k={k}"]
                msg += f" | AffineOLS R2={ols_s['R2']['mean']:.4f} | AffineRidge R2={rid_s['R2']['mean']:.4f}"
            logger.info(msg)

        # Per-source summary sorted by size descending
        per_source_diag = {}
        for s in sorted(eligible_sources, key=lambda x: -len(source_to_idx[x])):
            idx_s = source_to_idx[s]
            yt_s = y_clamped[idx_s]
            yp_s = y_pred[idx_s]
            per_source_diag[s] = {
                "n": int(len(idx_s)),
                "true_mean_bias_y_minus_ypred": round(float(np.mean(yt_s - yp_s)), 4),
                "true_median_bias_y_minus_ypred": round(float(np.median(yt_s - yp_s)), 4),
                "k0_MAE": round(float(mean_absolute_error(yt_s, yp_s)), 4),
                "k0_R2": round(float(r2_score(yt_s, yp_s)), 4) if np.var(yt_s) > 1e-12 else None,
                "k5_median_MAE_mean": round(float(np.mean(per_source_k5_mae[s])), 4),
                "k5_median_R2_mean": round(float(np.mean(per_source_k5_r2[s])), 4) if per_source_k5_r2[s] else None,
                "k5_bhat_mean": round(float(np.mean(per_source_k5_bhat[s])), 4),
            }

        # Highlight exact headline improvements k=0 -> k=3 and k=0 -> k=5
        med = methods_res["median_offset"]
        out_a["models"][model_name] = {
            "zero_shot_all_6889": all_metrics_k0,
            "zero_shot_eligible_n_ge_15": elig_metrics_k0,
            "calibration_methods": methods_res,
            "headline_improvements_median_offset": {
                "k0_all_to_k3_delta_R2": round(med["k=3"]["R2"]["mean"] - all_metrics_k0["R2"], 4),
                "k0_elig_to_k3_delta_R2": round(med["k=3"]["R2"]["mean"] - elig_metrics_k0["R2"], 4),
                "k0_all_to_k5_delta_R2": round(med["k=5"]["R2"]["mean"] - all_metrics_k0["R2"], 4),
                "k0_elig_to_k5_delta_R2": round(med["k=5"]["R2"]["mean"] - elig_metrics_k0["R2"], 4),
                "k0_all_to_k10_delta_R2": round(med["k=10"]["R2"]["mean"] - all_metrics_k0["R2"], 4),
                "k0_elig_to_k10_delta_R2": round(med["k=10"]["R2"]["mean"] - elig_metrics_k0["R2"], 4),
            },
            "per_source_diagnostics": per_source_diag,
        }

    return out_a


class NonlinearMLPAutoencoder(nn.Module):
    """Non-linear MLP Autoencoder with 64-d bottleneck, LayerNorm, and GELU."""

    def __init__(self, d_in: int, d_bottleneck: int = 64, d_hidden: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_bottleneck, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_in),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


def fit_transform_nonlinear_ae(
    lm_tr: np.ndarray,
    lm_te: np.ndarray,
    d_bottleneck: int,
    seed: int,
    device: torch.device,
    prev_init_fingerprint: list[float | None],
    epochs: int = 40,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Strictly inside-fold PyTorch Non-Linear MLP Autoencoder (64-d bottleneck).
    Instantiates fresh weights (including LayerNorm) and fresh AdamW optimizer per fold.
    """
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    d_in = lm_tr.shape[1]
    model = NonlinearMLPAutoencoder(d_in=d_in, d_bottleneck=d_bottleneck, d_hidden=256).to(device)

    # Runtime integrity assertion: verify fresh weights across folds
    init_fp = float(model.encoder[0].weight.detach().flatten()[0].item())
    if prev_init_fingerprint[0] is not None:
        assert init_fp != prev_init_fingerprint[0], "AE weights were not freshly reset across folds!"
    prev_init_fingerprint[0] = init_fp

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.MSELoss()

    x_tr_t = torch.from_numpy(lm_tr.astype(np.float32)).to(device)
    x_te_t = torch.from_numpy(lm_te.astype(np.float32)).to(device)
    n_tr = x_tr_t.shape[0]

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size].to(device)
            xb = x_tr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            x_hat, _ = model(xb)
            loss = loss_fn(x_hat, xb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        z_tr = model.encode(x_tr_t).cpu().numpy().astype(np.float32)
        x_te_hat, z_te_t = model(x_te_t)
        z_te = z_te_t.cpu().numpy().astype(np.float32)
        # Held-out reconstruction R2
        ss_res = float(torch.sum((x_te_t - x_te_hat) ** 2).item())
        ss_tot = float(torch.sum((x_te_t - torch.mean(x_te_t, dim=0, keepdim=True)) ** 2).item())
        recon_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    return z_tr, z_te, recon_r2


def fit_predict_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Fresh LightGBM instantiation per fold (exact parity with E5 Agent 1)."""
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
    return model.predict(X_te).astype(np.float64)


def run_part_b_nonlinear_compression(
    df: pd.DataFrame,
    y_clamped: np.ndarray,
    low_conflict_mask: np.ndarray,
    logger: logging.Logger,
) -> dict:
    """
    Part B: Non-Linear Embedding Compression Control vs. Linear PCA-64 (R1, R2, R3).
    Benchmarks Linear PCA-64, KernelPCA (RBF, 64-d), and PyTorch MLP Autoencoder (64-d)
    strictly inside-fold on ESM-2 35M (480-d) and Concat All-3 LMs (1,248-d).
    """
    logger.info("=== PART B: NON-LINEAR COMPRESSION CONTROL vs. LINEAR PCA-64 (R1, R2, R3) ===")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    logger.info(f"AE PyTorch device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    r1 = json.loads((PROC_DIR / "r1_legacy_splits.json").read_text(encoding="utf-8"))
    r2 = json.loads((PROC_DIR / "r2_scaffold_ood_refined_splits.json").read_text(encoding="utf-8"))
    r3 = json.loads((PROC_DIR / "r3_leave_source_out_splits.json").read_text(encoding="utf-8"))
    lm_npz = np.load(PROC_DIR / "e5_pretrained_lm_embeddings.npz")

    n = len(df)
    X_chemberta = np.nan_to_num(lm_npz["chemberta"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_pepclm = np.nan_to_num(lm_npz["pepclm"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_esm2 = np.nan_to_num(lm_npz["esm2"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_concat = np.hstack([X_chemberta, X_pepclm, X_esm2])
    assert X_esm2.shape == (n, 480)
    assert X_concat.shape == (n, 1248)

    # Exact E2 Chiral 2D features
    _, X_fp_chiral, X_desc, _ = compute_features(df["canonical_smiles"].tolist(), logger)

    embeddings = {
        "ESM2_35M_480d": X_esm2,
        "Concat_All3_1248d": X_concat,
    }

    cv_configs = [
        ("R1_10Fold_CV_Clamped", np.array(r1["cv10_fold_ids"], dtype=int), 10),
        ("R2_Hierarchical_OOD_Clamped", np.array(r2["fold_ids"], dtype=int), int(r2["n_folds"])),
        ("R3_Leave_Source_Out_Clamped", np.array(r3["fold_ids"], dtype=int), int(r3["n_folds"])),
    ]

    compressors = ["Linear_PCA_64", "KernelPCA_RBF_64", "Nonlinear_AE_64"]

    out_b = {
        "bottleneck_dim": 64,
        "device_ae": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "ae_architecture": "d_in -> 256 (LayerNorm+GELU) -> 64 -> 256 (LayerNorm+GELU) -> d_in, AdamW lr=1e-3, 40 epochs",
        "kernel_pca_config": "KernelPCA(n_components=64, kernel='rbf', gamma=1/d_in, eigen_solver='randomized')",
        "n_bootstrap": N_BOOT,
        "embeddings": {},
    }

    prev_init_fp = [None]

    for emb_idx, (emb_name, X_lm) in enumerate(embeddings.items()):
        logger.info(f"--- Embedding: {emb_name} {X_lm.shape} ---")
        out_b["embeddings"][emb_name] = {"regimes": {}}

        for reg_idx, (reg_name, fold_arr, n_folds) in enumerate(cv_configs):
            t_reg = time.time()
            oof_preds = {c: np.zeros(n, dtype=np.float64) for c in compressors}
            ae_recon_r2s = []
            pca_var_exp = []

            for f in range(n_folds):
                tr_idx = np.where(fold_arr != f)[0]
                te_idx = np.where(fold_arr == f)[0]
                assert len(np.intersect1d(tr_idx, te_idx)) == 0, "Train/test fold overlap!"

                fold_seed = SEED + 1000 * emb_idx + 100 * reg_idx + f

                # Inside-fold scaling
                desc_scaler = StandardScaler()
                desc_tr = desc_scaler.fit_transform(X_desc[tr_idx]).astype(np.float32)
                desc_te = desc_scaler.transform(X_desc[te_idx]).astype(np.float32)

                lm_scaler = StandardScaler()
                lm_tr = lm_scaler.fit_transform(X_lm[tr_idx]).astype(np.float32)
                lm_te = lm_scaler.transform(X_lm[te_idx]).astype(np.float32)

                fp_tr = X_fp_chiral[tr_idx]
                fp_te = X_fp_chiral[te_idx]
                y_tr = y_clamped[tr_idx]

                # (i) Linear PCA-64
                pca = PCA(n_components=64, svd_solver="randomized", random_state=fold_seed)
                z_pca_tr = pca.fit_transform(lm_tr).astype(np.float32)
                z_pca_te = pca.transform(lm_te).astype(np.float32)
                pca_var_exp.append(float(np.sum(pca.explained_variance_ratio_)))
                X_tr_pca = np.hstack([fp_tr, desc_tr, z_pca_tr])
                X_te_pca = np.hstack([fp_te, desc_te, z_pca_te])
                oof_preds["Linear_PCA_64"][te_idx] = fit_predict_lgbm(X_tr_pca, y_tr, X_te_pca, seed=fold_seed)

                # (ii) KernelPCA (RBF, 64-d)
                kpca = KernelPCA(
                    n_components=64,
                    kernel="rbf",
                    gamma=None,  # 1 / n_features on standardized embeddings
                    eigen_solver="randomized",
                    random_state=fold_seed,
                    n_jobs=N_JOBS,
                )
                z_kpca_tr = kpca.fit_transform(lm_tr).astype(np.float32)
                z_kpca_te = kpca.transform(lm_te).astype(np.float32)
                X_tr_kpca = np.hstack([fp_tr, desc_tr, z_kpca_tr])
                X_te_kpca = np.hstack([fp_te, desc_te, z_kpca_te])
                oof_preds["KernelPCA_RBF_64"][te_idx] = fit_predict_lgbm(X_tr_kpca, y_tr, X_te_kpca, seed=fold_seed)

                # (iii) PyTorch Non-Linear MLP Autoencoder (64-d)
                z_ae_tr, z_ae_te, recon_r2 = fit_transform_nonlinear_ae(
                    lm_tr=lm_tr,
                    lm_te=lm_te,
                    d_bottleneck=64,
                    seed=fold_seed,
                    device=device,
                    prev_init_fingerprint=prev_init_fp,
                    epochs=40,
                    batch_size=256,
                )
                ae_recon_r2s.append(recon_r2)
                X_tr_ae = np.hstack([fp_tr, desc_tr, z_ae_tr])
                X_te_ae = np.hstack([fp_te, desc_te, z_ae_te])
                oof_preds["Nonlinear_AE_64"][te_idx] = fit_predict_lgbm(X_tr_ae, y_tr, X_te_ae, seed=fold_seed)

            reg_res = {
                "n_folds": n_folds,
                "pca64_explained_variance_mean": round(float(np.mean(pca_var_exp)), 4),
                "ae64_heldout_recon_R2_mean": round(float(np.mean(ae_recon_r2s)), 4),
                "models": {},
                "paired_bootstrap_vs_Linear_PCA_64": {},
            }

            for c in compressors:
                m_all = compute_metrics(y_clamped, oof_preds[c])
                m_lc = compute_metrics(y_clamped[low_conflict_mask], oof_preds[c][low_conflict_mask])
                reg_res["models"][c] = {
                    "all": m_all,
                    "conflict_excluded_sd_le_05": m_lc,
                }

            for c in ["KernelPCA_RBF_64", "Nonlinear_AE_64"]:
                boot = paired_bootstrap_delta(
                    y_clamped,
                    oof_preds[c],
                    oof_preds["Linear_PCA_64"],
                    n_boot=N_BOOT,
                    seed=SEED,
                )
                reg_res["paired_bootstrap_vs_Linear_PCA_64"][c] = boot

            out_b["embeddings"][emb_name]["regimes"][reg_name] = reg_res

            pca_r2 = reg_res["models"]["Linear_PCA_64"]["all"]["R2"]
            kpca_r2 = reg_res["models"]["KernelPCA_RBF_64"]["all"]["R2"]
            ae_r2 = reg_res["models"]["Nonlinear_AE_64"]["all"]["R2"]
            b_kpca = reg_res["paired_bootstrap_vs_Linear_PCA_64"]["KernelPCA_RBF_64"]
            b_ae = reg_res["paired_bootstrap_vs_Linear_PCA_64"]["Nonlinear_AE_64"]
            logger.info(
                f"  [{emb_name} | {reg_name}] ({time.time() - t_reg:.1f}s) "
                f"PCA64={pca_r2:.4f} (var={reg_res['pca64_explained_variance_mean']:.3f}) | "
                f"KPCA64={kpca_r2:.4f} (dR2={b_kpca['delta_R2']['mean']:+.4f}, p={b_kpca['delta_R2']['p_value']:.4g}) | "
                f"AE64={ae_r2:.4f} (dR2={b_ae['delta_R2']['mean']:+.4f}, p={b_ae['delta_R2']['p_value']:.4g}, reconR2={reg_res['ae64_heldout_recon_R2_mean']:.3f})"
            )

    if device.type == "cuda":
        out_b["peak_cuda_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    else:
        out_b["peak_cuda_vram_mb"] = 0.0

    return out_b


def main():
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== REVIEWER 2 SPECIALIST: FEW-SHOT R3 CALIBRATION + NON-LINEAR COMPRESSION BENCHMARK ===")

    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    y_raw = df["logp_pampa"].to_numpy(dtype=np.float64)
    y_clamped = np.clip(y_raw, -8.0, -4.0)
    low_conflict_mask = df["is_low_conflict"].to_numpy(dtype=bool)

    part_a = run_part_a_fewshot_calibration(df, y_clamped, logger)
    part_b = run_part_b_nonlinear_compression(df, y_clamped, low_conflict_mask, logger)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "seed": SEED,
        "target_convention": "clamped_[-8,-4]",
        "part_a_fewshot_lab_calibration_r3": part_a,
        "part_b_nonlinear_compression_vs_pca64": part_b,
    }

    out_path = OUT_DIR / "rev2_fewshot_and_nonlinear.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(f"Saved verified results to: {out_path}")
    logger.info(f"Total elapsed time: {payload['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
