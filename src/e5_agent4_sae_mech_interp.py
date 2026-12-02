#!/usr/bin/env python3
"""
Experiment E5 — Agent 4: Mechanistic Interpretability & Top-K SAE Feature-Injection Architect.

Strictly adheres to AGENTS.md rigor invariants:
- Relative paths via Path(__file__).resolve().parent.parent
- Part A: 5-fold CV linear concept probing (RidgeCV, inside-fold scaling) of
  ChemBERTa-77M-MTR, ChemBERTa-77M-MLM, and ESM-2 35M against 7 biophysical permeability levers.
- Part B: Top-K Sparse Autoencoder (d_in=1248, d_sae=2048, K=32, unit-norm decoder columns,
  MSE + AuxK dead-latent loss) on concatenated standardized LM embeddings; identifies Top-12
  permeability-correlated monosemantic latents + 50-trial L2-norm-matched random-direction control.
- Part C: Strictly leak-free inside-fold Top-K SAE training & Top-32 latent injection into LightGBM
  across R1 (10-fold CV), R2 (Balanced Hierarchical OOD 5-fold), and R3 (Leave-Source-Out 5-fold),
  benchmarked against E2 LightGBM + TWO mandatory controls:
    1. Zero-SAE Raw-LM Control (E2_plus_RawPCA32_LGBM)
    2. L2-Norm-Matched Random-Direction Control (E2_plus_RandProj32_LGBM)
  with 2,000-replicate paired stratified bootstrap 95% CIs & two-sided p-values, conflict-excluded
  sensitivity subset, and R4 activity/stereoisomer cliff evaluation.
"""

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, ttest_ind
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from e2_refine_r2_and_baselines import (  # noqa: E402
    compute_features,
    compute_metrics,
    eval_r4_cliffs,
    paired_bootstrap_delta,
)

SEED = 42
N_BOOT = 2000
PROC_DIR = ROOT / "data" / "processed"
E2_DIR = ROOT / "results" / "e2"
RES_DIR = ROOT / "results" / "e5"
RES_DIR.mkdir(parents=True, exist_ok=True)

DESC_NAMES = [
    "MW",
    "HeavyAtoms",
    "HBD",
    "HBA",
    "TPSA",
    "TPSA_div_LabuteASA",
    "MolLogP",
    "MolMR",
    "RotBonds",
    "FractionCSP3",
    "NumRings",
    "NumAromaticRings",
    "NumAliphaticRings",
    "MaxRingSize",
    "LabuteASA",
    "MW_div_LabuteASA",
    "BertzCT",
    "Chi0v",
    "Chi1v",
    "Kappa1",
    "Kappa2",
    "HallKierAlpha",
    "N_Me_count",
    "Amide_NH_count",
    "N_methyl_amide_ratio",
    "D/L_stereochemical_balance",
]

CORE_7_LEVERS = [
    ("MW", 0),
    ("HBD", 2),
    ("TPSA", 4),
    ("MolLogP", 6),
    ("N_methyl_amide_ratio", 24),
    ("D/L_stereochemical_balance", 25),
    ("MaxRingSize", 13),
]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("E5_Agent4_SAE")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TopKSAE(nn.Module):
    """
    Top-K Sparse Autoencoder with tied-init unit-norm decoder columns and optional AuxK
    dead-latent revival loss (Gao et al., 2024).
    """

    def __init__(self, d_in: int = 1248, d_sae: int = 2048, k: int = 32):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Linear(d_in, d_sae, bias=True)
        self.W_dec = nn.Linear(d_sae, d_in, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.W_enc.weight, a=np.sqrt(5))
        nn.init.zeros_(self.W_enc.bias)
        nn.init.zeros_(self.b_pre)
        with torch.no_grad():
            self.W_dec.weight.copy_(self.W_enc.weight.T)
            self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self):
        self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=0, eps=1e-8)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x - self.b_pre
        pre = F.relu(self.W_enc(x_c))
        topk_vals, topk_idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, topk_idx, topk_vals)
        return z, pre

    def forward(self, x: torch.Tensor):
        z, pre = self.encode(x)
        x_hat = self.W_dec(z) + self.b_pre
        return x_hat, z, pre


def train_topk_sae(
    X_tr_std: np.ndarray,
    d_sae: int = 2048,
    k: int = 32,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 1e-3,
    aux_k: int = 64,
    aux_coef: float = 1.0 / 32.0,
    seed: int = SEED,
    device: torch.device = torch.device("cpu"),
) -> tuple[TopKSAE, dict]:
    """Freshly instantiate and train a Top-K SAE strictly on X_tr_std."""
    set_all_seeds(seed)
    d_in = X_tr_std.shape[1]
    model = TopKSAE(d_in=d_in, d_sae=d_sae, k=k).to(device)
    init_norm = float(model.W_enc.weight.data.norm().item())
    assert init_norm > 0.0, "SAE encoder weights failed initialization check"

    # Fresh optimizer per fit (AGENTS.md Section 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    X_t = torch.from_numpy(X_tr_std.astype(np.float32)).to(device)
    n = X_t.shape[0]
    steps_since_active = torch.zeros(d_sae, dtype=torch.long, device=device)

    model.train()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_t[idx]
            x_hat, z, pre = model(xb)
            recon_loss = F.mse_loss(x_hat, xb)

            # Track dead latents and apply AuxK loss to revive dormant atoms
            fired = (z > 0).any(dim=0)
            steps_since_active = torch.where(fired, torch.zeros_like(steps_since_active), steps_since_active + 1)
            dead_mask = steps_since_active >= 20
            loss = recon_loss
            if dead_mask.any():
                dead_pre = pre * dead_mask.float().unsqueeze(0)
                k_a = min(aux_k, int(dead_mask.sum().item()))
                if k_a > 0:
                    avals, aidx = torch.topk(dead_pre, k=k_a, dim=-1)
                    z_aux = torch.zeros_like(pre)
                    z_aux.scatter_(-1, aidx, avals)
                    residual = (xb - x_hat).detach()
                    aux_hat = model.W_dec(z_aux)
                    aux_loss = F.mse_loss(aux_hat, residual)
                    loss = recon_loss + aux_coef * aux_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.normalize_decoder_()
        scheduler.step()

    # Verify parameters actually updated
    final_norm = float(model.W_enc.weight.data.norm().item())
    assert abs(final_norm - init_norm) > 1e-6, "SAE weights did not update during training"

    # Evaluate training reconstruction stats
    model.eval()
    with torch.no_grad():
        x_hat_all, z_all, _ = model(X_t)
        mse = float(F.mse_loss(x_hat_all, X_t).item())
        var = float(X_t.var(unbiased=False).item())
        r2 = 1.0 - mse / max(var, 1e-12)
        active_counts = (z_all > 0).sum(dim=0).cpu().numpy()
        dead_frac = float(np.mean(active_counts == 0))
        mean_l0 = float((z_all > 0).float().sum(dim=-1).mean().item())
        dec_norms = model.W_dec.weight.data.norm(dim=0).cpu().numpy()
        assert np.allclose(dec_norms, 1.0, atol=1e-4), "Decoder columns are not unit-norm!"

    stats = {
        "recon_mse": round(mse, 5),
        "recon_r2": round(r2, 4),
        "dead_latent_count": int(np.sum(active_counts == 0)),
        "dead_latent_frac": round(dead_frac, 4),
        "mean_l0": round(mean_l0, 2),
    }
    return model, stats


@torch.no_grad()
def encode_sae(model: TopKSAE, X_std: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(X_std), batch_size):
        xb = torch.from_numpy(X_std[start : start + batch_size].astype(np.float32)).to(device)
        z, _ = model.encode(xb)
        outs.append(z.cpu().numpy())
    return np.vstack(outs).astype(np.float32)


def run_part_a_linear_probing(
    lm_dict: dict[str, np.ndarray], X_desc: np.ndarray, logger: logging.Logger
) -> dict:
    """Part A: 5-fold CV RidgeCV linear concept probing against 7 biophysical permeability levers."""
    logger.info("=== PART A: Linear Concept Probing (5-Fold CV RidgeCV, Inside-Fold Scaling) ===")
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    alphas = np.logspace(-2, 4, 13)
    probe_results = {}

    for lm_name, X_lm in lm_dict.items():
        probe_results[lm_name] = {}
        for lever_name, col_idx in CORE_7_LEVERS:
            y = X_desc[:, col_idx].astype(np.float64)
            oof = np.zeros(len(y), dtype=np.float64)
            for tr_idx, te_idx in kf.split(X_lm):
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_lm[tr_idx])
                X_te = scaler.transform(X_lm[te_idx])
                reg = RidgeCV(alphas=alphas)
                reg.fit(X_tr, y[tr_idx])
                oof[te_idx] = reg.predict(X_te)
            r2 = float(r2_score(y, oof))
            r_val = float(np.corrcoef(y, oof)[0, 1]) if np.std(oof) > 1e-12 else 0.0
            probe_results[lm_name][lever_name] = {"R2": round(r2, 4), "R": round(r_val, 4)}
        summary_str = ", ".join(f"{k}={v['R2']:.3f}" for k, v in probe_results[lm_name].items())
        logger.info(f"  [Probe {lm_name}] R2: {summary_str}")

    return probe_results


def run_part_b_sae_discovery(
    X_lm_concat: np.ndarray,
    X_desc: np.ndarray,
    y_clamped: np.ndarray,
    device: torch.device,
    logger: logging.Logger,
) -> dict:
    """Part B: Full-corpus Top-K SAE monosemantic concept discovery + 50-trial random control."""
    logger.info("=== PART B: Top-K SAE Monosemantic Concept Discovery (d_in=1248, d_sae=2048, K=32) ===")
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_lm_concat).astype(np.float32)

    model, sae_stats = train_topk_sae(
        X_std, d_sae=2048, k=32, epochs=80, batch_size=256, lr=1e-3, seed=SEED, device=device
    )
    Z = encode_sae(model, X_std, device=device)
    W_dec = model.W_dec.weight.data.cpu().numpy()  # shape (1248, 2048)

    logger.info(
        f"  Full-corpus Top-K SAE: Recon R2={sae_stats['recon_r2']:.4f}, "
        f"Dead latents={sae_stats['dead_latent_count']}/2048 ({100*sae_stats['dead_latent_frac']:.2f}%), "
        f"Mean L0={sae_stats['mean_l0']:.2f}"
    )

    # Correlate every active latent with y_clamped (logP_PAMPA)
    y_c = y_clamped - y_clamped.mean()
    y_norm = np.linalg.norm(y_c)
    z_std_col = Z.std(axis=0)
    active_mask = z_std_col > 1e-8

    r_logp = np.zeros(Z.shape[1], dtype=np.float64)
    Z_act = Z[:, active_mask]
    Z_c = Z_act - Z_act.mean(axis=0, keepdims=True)
    r_logp[active_mask] = (Z_c.T @ y_c) / (np.linalg.norm(Z_c, axis=0) * y_norm + 1e-12)

    # 50-trial L2-norm-matched random-direction control (AGENTS.md Section 3)
    # Draw 50 random sparse/dense unit-direction trials of size 2048 (same top-K sparsity structure)
    rng = np.random.default_rng(SEED)
    rand_max_abs_r = []
    rand_top12_mean_abs_r = []
    for _ in range(50):
        # Random orthogonal/unit directions in 1248-d space with ReLU+TopK(32) sparsity
        W_rand = rng.standard_normal((1248, 2048)).astype(np.float32)
        W_rand /= np.linalg.norm(W_rand, axis=0, keepdims=True) + 1e-8
        proj = np.maximum(X_std @ W_rand, 0.0)
        # Apply Top-K=32 per row
        idx_part = np.argpartition(proj, -32, axis=1)[:, -32:]
        Z_r = np.zeros_like(proj)
        rows = np.arange(len(X_std))[:, None]
        Z_r[rows, idx_part] = proj[rows, idx_part]
        z_r_std = Z_r.std(axis=0)
        m_r = z_r_std > 1e-8
        Zr_c = Z_r[:, m_r] - Z_r[:, m_r].mean(axis=0, keepdims=True)
        rr = np.abs((Zr_c.T @ y_c) / (np.linalg.norm(Zr_c, axis=0) * y_norm + 1e-12))
        top12_rr = np.sort(rr)[-12:]
        rand_max_abs_r.append(float(top12_rr[-1]))
        rand_top12_mean_abs_r.append(float(top12_rr.mean()))

    # Identify Top-12 permeability-correlated sparse SAE latents
    top12_ids = np.argsort(np.abs(r_logp))[::-1][:12]
    sae_top12_mean_abs_r = float(np.mean(np.abs(r_logp[top12_ids])))
    sae_max_abs_r = float(np.max(np.abs(r_logp[top12_ids])))

    # Standardize all 26 descriptors for fast concept correlation
    desc_c = X_desc - X_desc.mean(axis=0, keepdims=True)
    desc_norms = np.linalg.norm(desc_c, axis=0) + 1e-12
    core_indices = [idx for _, idx in CORE_7_LEVERS]

    high_perm_mask = y_clamped >= -5.5
    low_perm_mask = y_clamped <= -7.0

    top12_records = []
    for rank, lid in enumerate(top12_ids, start=1):
        z_col = Z[:, lid]
        act_mask = z_col > 0
        freq_pct = float(100.0 * np.mean(act_mask))
        r_p, p_p = pearsonr(z_col, y_clamped)

        # Correlation with all 26 biophysical concepts
        zc = z_col - z_col.mean()
        r_all_desc = (desc_c.T @ zc) / (desc_norms * (np.linalg.norm(zc) + 1e-12))
        best_all_idx = int(np.argmax(np.abs(r_all_desc)))
        best_core_idx = core_indices[int(np.argmax(np.abs(r_all_desc[core_indices])))]

        # High vs Low permeability distinction
        mean_logp_active = float(y_clamped[act_mask].mean()) if act_mask.any() else float("nan")
        mean_logp_inactive = float(y_clamped[~act_mask].mean()) if (~act_mask).any() else float("nan")
        delta_logp = mean_logp_active - mean_logp_inactive
        t_stat, t_pval = ttest_ind(y_clamped[act_mask], y_clamped[~act_mask], equal_var=False) if (act_mask.sum() > 2 and (~act_mask).sum() > 2) else (0.0, 1.0)
        high_perm_rate = float(100.0 * np.mean(high_perm_mask[act_mask])) if act_mask.any() else 0.0
        low_perm_rate = float(100.0 * np.mean(low_perm_mask[act_mask])) if act_mask.any() else 0.0

        # Decoder L2 energy breakdown across the 3 LM blocks:
        # [0:384]=ChemBERTa-MTR, [384:768]=ChemBERTa-MLM, [768:1248]=ESM-2
        w_col = W_dec[:, lid]
        e_mtr = float(np.sum(w_col[:384] ** 2))
        e_mlm = float(np.sum(w_col[384:768] ** 2))
        e_esm = float(np.sum(w_col[768:] ** 2))
        e_tot = e_mtr + e_mlm + e_esm + 1e-12

        direction = "High-Perm Enriched" if delta_logp > 0 else "Low-Perm Enriched"
        rec = {
            "rank": rank,
            "latent_id": int(lid),
            "active_freq_pct": round(freq_pct, 2),
            "r_logP": round(float(r_p), 4),
            "p_logP": float(f"{p_p:.3e}"),
            "top_concept_all26": DESC_NAMES[best_all_idx],
            "r_concept_all26": round(float(r_all_desc[best_all_idx]), 4),
            "top_concept_core7": DESC_NAMES[best_core_idx],
            "r_concept_core7": round(float(r_all_desc[best_core_idx]), 4),
            "mean_logP_active": round(mean_logp_active, 3),
            "mean_logP_inactive": round(mean_logp_inactive, 3),
            "delta_logP_active_minus_inactive": round(delta_logp, 3),
            "welch_t": round(float(t_stat), 2),
            "welch_p": float(f"{t_pval:.3e}"),
            "high_perm_pct_when_active": round(high_perm_rate, 1),
            "low_perm_pct_when_active": round(low_perm_rate, 1),
            "direction": direction,
            "lm_energy_frac": {
                "ChemBERTa_MTR": round(e_mtr / e_tot, 3),
                "ChemBERTa_MLM": round(e_mlm / e_tot, 3),
                "ESM2_35M": round(e_esm / e_tot, 3),
            },
        }
        top12_records.append(rec)
        logger.info(
            f"  Rank {rank:2d} | Latent #{lid:4d} | freq={freq_pct:5.1f}% | r(logP)={r_p:+.3f} | "
            f"TopConcept={rec['top_concept_all26']} (r={rec['r_concept_all26']:+.3f}) | "
            f"ΔlogP(act-inact)={delta_logp:+.3f} ({direction})"
        )

    rand_control = {
        "n_trials": 50,
        "sae_max_abs_r": round(sae_max_abs_r, 4),
        "rand_max_abs_r_mean": round(float(np.mean(rand_max_abs_r)), 4),
        "rand_max_abs_r_sd": round(float(np.std(rand_max_abs_r)), 4),
        "sae_top12_mean_abs_r": round(sae_top12_mean_abs_r, 4),
        "rand_top12_mean_abs_r_mean": round(float(np.mean(rand_top12_mean_abs_r)), 4),
        "rand_top12_mean_abs_r_sd": round(float(np.std(rand_top12_mean_abs_r)), 4),
        "empirical_p_top12_exceeds_rand": round(
            float((np.sum(np.array(rand_top12_mean_abs_r) >= sae_top12_mean_abs_r) + 1) / 51.0), 4
        ),
    }
    logger.info(
        f"  [50-Trial Random-Direction Control] SAE Top-12 mean |r|={rand_control['sae_top12_mean_abs_r']:.4f} "
        f"vs Random Top-K={rand_control['rand_top12_mean_abs_r_mean']:.4f} ± {rand_control['rand_top12_mean_abs_r_sd']:.4f} "
        f"(empirical p={rand_control['empirical_p_top12_exceeds_rand']:.4f})"
    )

    return {
        "sae_stats": sae_stats,
        "random_direction_control_50trials": rand_control,
        "top12_latents": top12_records,
    }


def fit_predict_lgbm_with_extra(
    X_fp_tr: np.ndarray,
    X_desc_tr: np.ndarray,
    F_extra_tr: np.ndarray,
    y_tr: np.ndarray,
    X_fp_te: np.ndarray,
    X_desc_te: np.ndarray,
    F_extra_te: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Fresh LightGBM matching E2 hyperparameters with inside-fold standardization of descriptors + extra features."""
    sc_desc = StandardScaler()
    sc_ext = StandardScaler()
    X_tr = np.hstack([X_fp_tr, sc_desc.fit_transform(X_desc_tr), sc_ext.fit_transform(F_extra_tr)])
    X_te = np.hstack([X_fp_te, sc_desc.transform(X_desc_te), sc_ext.transform(F_extra_te)])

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
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_tr, y_tr)
    return model.predict(X_te).astype(np.float64)


def run_part_c_leakfree_benchmark(
    X_fp_c: np.ndarray,
    X_desc: np.ndarray,
    X_lm_concat: np.ndarray,
    y_clamped: np.ndarray,
    low_conflict_mask: np.ndarray,
    e2_oof_df: pd.DataFrame,
    mmp_df: pd.DataFrame,
    cv_configs: list[tuple[str, np.ndarray, int]],
    device: torch.device,
    logger: logging.Logger,
) -> tuple[dict, pd.DataFrame]:
    """
    Part C: Strictly inside-fold Top-K SAE training & Top-32 latent injection vs
    Zero-SAE Raw-LM Control (RawPCA32) and L2-Norm-Matched Random-Direction Control (RandProj32).
    """
    logger.info("=== PART C: Leak-Free Inside-Fold SAE Feature Injection Benchmark ===")
    n = len(y_clamped)
    model_names = [
        "E2_plus_SAE32_LGBM",
        "E2_plus_RawPCA32_LGBM",
        "E2_plus_RandProj32_LGBM",
    ]
    part_c = {
        "regimes": {},
        "fold_sae_diagnostics": {},
        "bootstrap_comparisons": {},
        "r4_cliffs": {},
    }
    oof_cols = {}

    for reg_name, fold_arr, n_folds in cv_configs:
        logger.info(f"--- Evaluating {reg_name} ({n_folds} folds, strictly inside-fold SAE/PCA/RandProj) ---")
        oof_preds = {m: np.zeros(n, dtype=np.float64) for m in model_names}
        fold_diags = []

        for f in range(n_folds):
            te_idx = np.where(fold_arr == f)[0]
            tr_idx = np.where(fold_arr != f)[0]
            y_tr = y_clamped[tr_idx]

            # 1. Inside-fold LM standardization
            lm_scaler = StandardScaler()
            X_lm_tr_std = lm_scaler.fit_transform(X_lm_concat[tr_idx]).astype(np.float32)
            X_lm_te_std = lm_scaler.transform(X_lm_concat[te_idx]).astype(np.float32)

            # 2. Inside-fold Top-K SAE fit (training fold ONLY!)
            sae_model, sae_diag = train_topk_sae(
                X_lm_tr_std,
                d_sae=2048,
                k=32,
                epochs=50,
                batch_size=256,
                lr=1e-3,
                seed=SEED + f,
                device=device,
            )
            Z_tr = encode_sae(sae_model, X_lm_tr_std, device=device)
            Z_te = encode_sae(sae_model, X_lm_te_std, device=device)

            # 3. Select Top-32 training-fold permeability-correlated SAE latents (ZERO test leakage!)
            yc = y_tr - y_tr.mean()
            yn = np.linalg.norm(yc) + 1e-12
            z_stds = Z_tr.std(axis=0)
            act = z_stds > 1e-8
            r_tr = np.zeros(Z_tr.shape[1], dtype=np.float64)
            Zc = Z_tr[:, act] - Z_tr[:, act].mean(axis=0, keepdims=True)
            r_tr[act] = np.abs((Zc.T @ yc) / (np.linalg.norm(Zc, axis=0) * yn + 1e-12))
            top32 = np.argsort(r_tr)[::-1][:32]

            F_sae_tr = Z_tr[:, top32]
            F_sae_te = Z_te[:, top32]

            # 4. Control 1: Zero-SAE Raw-LM PCA-32 (fit on training fold ONLY)
            pca = PCA(n_components=32, random_state=SEED + f)
            F_pca_tr = pca.fit_transform(X_lm_tr_std).astype(np.float32)
            F_pca_te = pca.transform(X_lm_te_std).astype(np.float32)

            # 5. Control 2: L2-Norm-Matched Random-Direction Control (32 orthonormal projections,
            # scaled to match training-fold SAE32 column L2 norms)
            rng = np.random.default_rng(SEED + 1000 + f)
            G = rng.standard_normal((X_lm_tr_std.shape[1], 32))
            Q, _ = np.linalg.qr(G)
            Q = Q.astype(np.float32)
            F_rnd_tr = X_lm_tr_std @ Q
            F_rnd_te = X_lm_te_std @ Q
            sae_col_norms = np.linalg.norm(F_sae_tr, axis=0, keepdims=True) + 1e-8
            rnd_col_norms = np.linalg.norm(F_rnd_tr, axis=0, keepdims=True) + 1e-8
            scale_factor = sae_col_norms / rnd_col_norms
            F_rnd_tr = F_rnd_tr * scale_factor
            F_rnd_te = F_rnd_te * scale_factor
            assert np.allclose(
                np.linalg.norm(F_rnd_tr, axis=0), np.linalg.norm(F_sae_tr, axis=0), rtol=1e-3
            ), "Random control L2 norms did not match SAE32!"

            fold_diags.append(
                {
                    "fold": int(f),
                    "n_train": int(len(tr_idx)),
                    "n_test": int(len(te_idx)),
                    "sae_recon_r2": sae_diag["recon_r2"],
                    "sae_dead_frac": sae_diag["dead_latent_frac"],
                    "top32_tr_mean_abs_r": round(float(np.mean(r_tr[top32])), 4),
                    "pca32_explained_var": round(float(np.sum(pca.explained_variance_ratio_)), 4),
                }
            )

            # 6. Train & predict LightGBM for all 3 variants
            for mname, F_tr, F_te in [
                ("E2_plus_SAE32_LGBM", F_sae_tr, F_sae_te),
                ("E2_plus_RawPCA32_LGBM", F_pca_tr, F_pca_te),
                ("E2_plus_RandProj32_LGBM", F_rnd_tr, F_rnd_te),
            ]:
                oof_preds[mname][te_idx] = fit_predict_lgbm_with_extra(
                    X_fp_c[tr_idx],
                    X_desc[tr_idx],
                    F_tr,
                    y_tr,
                    X_fp_c[te_idx],
                    X_desc[te_idx],
                    F_te,
                    seed=SEED + f,
                )

        # Retrieve E2 baseline OOF from e2_oof_predictions.csv
        e2_col = f"{reg_name}__LGBM_Chiral_PhysChem"
        e2_oof = e2_oof_df[e2_col].to_numpy(dtype=np.float64)

        part_c["regimes"][reg_name] = {
            "E2_LGBM_Chiral_PhysChem": {
                "all": compute_metrics(y_clamped, e2_oof),
                "conflict_excluded_sd_le_05": compute_metrics(
                    y_clamped[low_conflict_mask], e2_oof[low_conflict_mask]
                ),
            }
        }
        part_c["fold_sae_diagnostics"][reg_name] = fold_diags

        for mname in model_names:
            oof_cols[f"{reg_name}__{mname}"] = np.round(oof_preds[mname], 5)
            m_all = compute_metrics(y_clamped, oof_preds[mname])
            m_low = compute_metrics(y_clamped[low_conflict_mask], oof_preds[mname][low_conflict_mask])
            part_c["regimes"][reg_name][mname] = {"all": m_all, "conflict_excluded_sd_le_05": m_low}
            logger.info(f"  [{reg_name}] {mname}: ALL={m_all}")

        # Paired stratified bootstrap (2,000 replicates)
        part_c["bootstrap_comparisons"][reg_name] = {
            "SAE32_vs_E2": paired_bootstrap_delta(
                y_clamped, oof_preds["E2_plus_SAE32_LGBM"], e2_oof, n_boot=N_BOOT, seed=SEED
            ),
            "SAE32_vs_RawPCA32_ZeroSAE": paired_bootstrap_delta(
                y_clamped,
                oof_preds["E2_plus_SAE32_LGBM"],
                oof_preds["E2_plus_RawPCA32_LGBM"],
                n_boot=N_BOOT,
                seed=SEED,
            ),
            "SAE32_vs_RandProj32_Matched": paired_bootstrap_delta(
                y_clamped,
                oof_preds["E2_plus_SAE32_LGBM"],
                oof_preds["E2_plus_RandProj32_LGBM"],
                n_boot=N_BOOT,
                seed=SEED,
            ),
            "RawPCA32_vs_E2": paired_bootstrap_delta(
                y_clamped, oof_preds["E2_plus_RawPCA32_LGBM"], e2_oof, n_boot=N_BOOT, seed=SEED
            ),
            "RandProj32_vs_E2": paired_bootstrap_delta(
                y_clamped, oof_preds["E2_plus_RandProj32_LGBM"], e2_oof, n_boot=N_BOOT, seed=SEED
            ),
        }

        # R4 Activity Cliffs & Stereoisomer Cliffs
        part_c["r4_cliffs"][reg_name] = {
            "E2_LGBM_Chiral_PhysChem": eval_r4_cliffs(mmp_df, y_clamped, e2_oof),
            **{m: eval_r4_cliffs(mmp_df, y_clamped, oof_preds[m]) for m in model_names},
        }

    return part_c, pd.DataFrame(oof_cols)


def write_markdown_report(results: dict, out_path: Path):
    """Programmatically generate E5_SAE_Monosemantic_Concepts.md directly from saved JSON results."""
    pa = results["part_a_linear_probing"]
    pb = results["part_b_sae_discovery"]
    pc = results["part_c_leakfree_benchmark"]
    sae_st = pb["sae_stats"]
    rc = pb["random_direction_control_50trials"]

    lines = [
        "# Experiment E5 (Agent 4): Mechanistic Interpretability & Top-K SAE Feature-Injection Report",
        "",
        f"**Generated Programmatically:** {results['timestamp_utc']}  ",
        f"**Hardware:** `{results['hardware']['device']}` | **Peak CUDA VRAM:** `{results['hardware']['peak_vram_mb']:.2f} MB` | **Runtime:** `{results['elapsed_seconds']} s`",
        "",
        "## 1. Part A — Linear Concept Probing ($R^2$, 5-Fold CV RidgeCV, Inside-Fold Scaling)",
        "Which pretrained foundation model encodes which biophysical cyclic-peptide permeability lever?",
        "",
        "| Pretrained LM | MW | HBD | TPSA | MolLogP | N-Me Ratio | D/L Balance | MaxRingSize | Mean $R^2$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    levers = [name for name, _ in CORE_7_LEVERS]
    for lm_name, lmap in pa.items():
        vals = [lmap[lv]["R2"] for lv in levers]
        mean_r2 = float(np.mean(vals))
        row_cells = " | ".join(f"{v:.4f}" for v in vals)
        lines.append(f"| **{lm_name}** | {row_cells} | **{mean_r2:.4f}** |")

    lines += [
        "",
        "## 2. Part B — Top-K Sparse Autoencoder (SAE) Monosemantic Concept Discovery",
        f"- **Architecture:** `d_in = 1248` (standardized `ChemBERTa-77M-MTR [384] + ChemBERTa-77M-MLM [384] + ESM-2 35M [480]`), `d_sae = 2048`, `K = 32` active latents/peptide, unit-norm decoder columns, MSE + AuxK loss.",
        f"- **Reconstruction Quality:** $R^2 = {sae_st['recon_r2']:.4f}$ (MSE = `{sae_st['recon_mse']:.5f}`), Mean $L_0 = {sae_st['mean_l0']:.2f}$, Dead Latents = `{sae_st['dead_latent_count']}/2048` (`{100*sae_st['dead_latent_frac']:.2f}%`).",
        f"- **50-Trial L2-Norm-Matched Random-Direction Control (Top-K=32):** SAE Top-12 mean $|r|(\\text{{latent}}, \\log P) = \\mathbf{{{rc['sae_top12_mean_abs_r']:.4f}}}$ (max $= {rc['sae_max_abs_r']:.4f}$) vs. Random-Direction Top-K $= {rc['rand_top12_mean_abs_r_mean']:.4f} \\pm {rc['rand_top12_mean_abs_r_sd']:.4f}$ (empirical $p = {rc['empirical_p_top12_exceeds_rand']:.4f}$).",
        "",
        "### Top-12 Permeability-Correlated Sparse SAE Latents",
        "| Rank | Latent ID | Active (%) | $r(\\text{latent}, \\log P)$ | #1 Biophysical Concept (All 26) | $r_{\\text{concept}}$ | $\\overline{\\log P}_{\\text{act}}$ vs $\\overline{\\log P}_{\\text{inact}}$ ($\\Delta$) | Direction | LM Energy (MTR / MLM / ESM2) |",
        "| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :--- | :---: |",
    ]
    for r in pb["top12_latents"]:
        e = r["lm_energy_frac"]
        lines.append(
            f"| {r['rank']} | `#{r['latent_id']}` | {r['active_freq_pct']:.1f}% | {r['r_logP']:+.4f} | "
            f"`{r['top_concept_all26']}` | {r['r_concept_all26']:+.4f} | "
            f"{r['mean_logP_active']:.2f} vs {r['mean_logP_inactive']:.2f} ({r['delta_logP_active_minus_inactive']:+.2f}) | "
            f"{r['direction']} | {e['ChemBERTa_MTR']:.2f} / {e['ChemBERTa_MLM']:.2f} / {e['ESM2_35M']:.2f} |"
        )

    lines += [
        "",
        "## 3. Part C — Leak-Free Inside-Fold SAE Feature Injection Benchmark",
        "All Top-K SAEs, Top-32 latent selections, PCA-32 projections, and L2-norm-matched random orthogonal projections were fit **strictly inside each training fold** with zero test leakage.",
        "",
    ]

    for reg_name in ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]:
        lines += [
            f"### {reg_name}",
            "| Model | MAE | RMSE | $R$ | $R^2$ | Spearman $\\rho$ | Conflict-Excl. $R^2$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mname in [
            "E2_LGBM_Chiral_PhysChem",
            "E2_plus_SAE32_LGBM",
            "E2_plus_RawPCA32_LGBM",
            "E2_plus_RandProj32_LGBM",
        ]:
            m = pc["regimes"][reg_name][mname]["all"]
            mc = pc["regimes"][reg_name][mname]["conflict_excluded_sd_le_05"]
            lines.append(
                f"| **{mname}** | {m['MAE']:.4f} | {m['RMSE']:.4f} | {m['R']:.4f} | {m['R2']:.4f} | {m['Spearman']:.4f} | {mc['R2']:.4f} |"
            )
        lines.append("")

    lines += [
        "### Paired Stratified Bootstrap Significance (2,000 Replicates; Negative $\\Delta$MAE / Positive $\\Delta R^2$ = First Model Better)",
        "| Regime | Comparison | $\\Delta$MAE (95% CI, $p$) | $\\Delta R^2$ (95% CI, $p$) |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for reg_name in ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]:
        for cname in [
            "SAE32_vs_E2",
            "SAE32_vs_RawPCA32_ZeroSAE",
            "SAE32_vs_RandProj32_Matched",
            "RawPCA32_vs_E2",
        ]:
            b = pc["bootstrap_comparisons"][reg_name][cname]
            dm = b["delta_MAE"]
            dr = b["delta_R2"]
            lines.append(
                f"| {reg_name} | `{cname}` | {dm['mean']:+.4f} [{dm['ci95'][0]:+.4f}, {dm['ci95'][1]:+.4f}], $p={dm['p_value']:.4g}$ | "
                f"{dr['mean']:+.4f} [{dr['ci95'][0]:+.4f}, {dr['ci95'][1]:+.4f}], $p={dr['p_value']:.4g}$ |"
            )

    lines += [
        "",
        "### Regime R4 — Activity Cliffs ($|\\Delta\\log P| \\ge 1.0$) & Stereoisomer Cliffs (Out-of-Fold)",
        "| Evaluation OOF | Model | All Cliffs DirAcc (%) | All Cliffs $\\Delta$MAE | Stereo Cliffs DirAcc (%) | Stereo Cliffs $\\Delta$MAE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for reg_name in ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]:
        for mname in [
            "E2_LGBM_Chiral_PhysChem",
            "E2_plus_SAE32_LGBM",
            "E2_plus_RawPCA32_LGBM",
            "E2_plus_RandProj32_LGBM",
        ]:
            st = pc["r4_cliffs"][reg_name][mname]
            lines.append(
                f"| {reg_name} | **{mname}** | {st['activity_cliffs_ge1']['dir_acc_pct']:.2f}% | "
                f"{st['activity_cliffs_ge1']['delta_MAE']:.4f} | {st['stereoisomer_cliffs_ge1']['dir_acc_pct']:.2f}% | "
                f"{st['stereoisomer_cliffs_ge1']['delta_MAE']:.4f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    t0 = time.time()
    logger = setup_logger()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    logger.info(f"=== STARTING E5 AGENT 4 (Top-K SAE Mech Interp & Feature Injection) on {device} ===")

    # 1. Load cached canonical dataset, splits, E2 OOF, and pretrained LM embeddings
    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    r1 = json.loads((PROC_DIR / "r1_legacy_splits.json").read_text(encoding="utf-8"))
    r2 = json.loads((PROC_DIR / "r2_scaffold_ood_refined_splits.json").read_text(encoding="utf-8"))
    r3 = json.loads((PROC_DIR / "r3_leave_source_out_splits.json").read_text(encoding="utf-8"))
    mmp_df = pd.read_csv(PROC_DIR / "r4_activity_cliffs_mmp.csv")
    e2_oof_df = pd.read_csv(E2_DIR / "e2_oof_predictions.csv")

    npz = np.load(PROC_DIR / "e5_pretrained_lm_embeddings.npz", allow_pickle=True)
    X_chem_mtr = npz["chemberta"].astype(np.float32)  # (6889, 384)
    X_chem_mlm = npz["pepclm"].astype(np.float32)     # (6889, 384)
    X_esm2 = npz["esm2"].astype(np.float32)           # (6889, 480)
    assert len(df) == len(X_chem_mtr) == len(X_chem_mlm) == len(X_esm2) == len(e2_oof_df)
    assert np.array_equal(df["CycPeptMPDB_ID"].to_numpy(), e2_oof_df["CycPeptMPDB_ID"].to_numpy())

    X_lm_concat = np.hstack([X_chem_mtr, X_chem_mlm, X_esm2]).astype(np.float32)  # (6889, 1248)
    y_raw = df["logp_pampa"].to_numpy(dtype=np.float64)
    y_clamped = np.clip(y_raw, -8.0, -4.0)
    low_conflict_mask = df["is_low_conflict"].to_numpy(dtype=bool)

    # Compute RDKit chiral FP + 26 open-source physicochemical descriptors
    _, X_fp_c, X_desc, _ = compute_features(df["canonical_smiles"].tolist(), logger)

    # 2. Part A — Linear Concept Probing
    lm_dict = {
        "ChemBERTa-77M-MTR": X_chem_mtr,
        "ChemBERTa-77M-MLM": X_chem_mlm,
        "ESM-2-35M": X_esm2,
        "Concat_All3_LMs": X_lm_concat,
    }
    part_a = run_part_a_linear_probing(lm_dict, X_desc, logger)

    # 3. Part B — Full-Corpus Top-K SAE Monosemantic Concept Discovery
    part_b = run_part_b_sae_discovery(X_lm_concat, X_desc, y_clamped, device, logger)

    # 4. Part C — Leak-Free Inside-Fold SAE Feature Injection Benchmark
    cv_configs = [
        ("R1_10Fold_CV_Clamped", np.array(r1["cv10_fold_ids"]), 10),
        ("R2_Hierarchical_OOD_Clamped", np.array(r2["fold_ids"]), int(r2["n_folds"])),
        ("R3_Leave_Source_Out_Clamped", np.array(r3["fold_ids"]), int(r3["n_folds"])),
    ]
    part_c, oof_extra_df = run_part_c_leakfree_benchmark(
        X_fp_c, X_desc, X_lm_concat, y_clamped, low_conflict_mask, e2_oof_df, mmp_df, cv_configs, device, logger
    )

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0
    )
    elapsed = round(time.time() - t0, 2)

    # 5. Save outputs ONLY to results/e5/agent4_sae_results.json, agent4_sae_oof.csv, E5_SAE_Monosemantic_Concepts.md
    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "hardware": {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "peak_vram_mb": peak_vram_mb,
        },
        "n_molecules": int(len(df)),
        "lm_dims": {"ChemBERTa-77M-MTR": 384, "ChemBERTa-77M-MLM": 384, "ESM-2-35M": 480, "concat": 1248},
        "sae_hyperparams": {"d_in": 1248, "d_sae": 2048, "k": 32, "unit_norm_decoder": True, "aux_k": 64},
        "part_a_linear_probing": part_a,
        "part_b_sae_discovery": part_b,
        "part_c_leakfree_benchmark": part_c,
    }

    (RES_DIR / "agent4_sae_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    oof_out = pd.concat(
        [
            pd.DataFrame({"CycPeptMPDB_ID": df["CycPeptMPDB_ID"], "y_raw": y_raw, "y_clamped": y_clamped}),
            oof_extra_df,
        ],
        axis=1,
    )
    oof_out.to_csv(RES_DIR / "agent4_sae_oof.csv", index=False)

    write_markdown_report(results, RES_DIR / "E5_SAE_Monosemantic_Concepts.md")
    logger.info(f"=== AGENT 4 COMPLETED SUCCESSFULLY in {elapsed}s (Peak VRAM: {peak_vram_mb} MB) ===")


if __name__ == "__main__":
    main()
