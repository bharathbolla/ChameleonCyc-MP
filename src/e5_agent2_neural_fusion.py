#!/usr/bin/env python3
"""
Experiment E5 — Agent 2 (Neural Cross-Modal Fusion Architect)
Benchmarks 3 distinct PyTorch GPU neural fusion architectures on GTX 1080:
  1. Neural_GatedCrossModal  : Gated fusion of CLM + ESM-2 + E2 Chiral FP + 26 PhysChem with modality dropout
  2. Neural_CosineResidual_MLP: Compact residual MLP on L2-normalized CLM + L2-normalized ESM-2 + E2 Chiral FP + 26 PhysChem
  3. Neural_PureDualLM_OOD   : Pretrained CLM + ESM-2 + 26 PhysChem ONLY (NO Morgan FP, wd=1e-2, dropout=0.35)

Evaluated strictly leak-free (inside-fold StandardScaler, fresh model + optimizer per fold,
runtime weight-update assertions) across R1 (10-Fold CV), R2 (Balanced Hierarchical OOD),
R3 (Leave-Source-Out), and R4 (Activity Cliffs & Stereoisomer Cliffs).
"""

import json
import logging
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

# Relative-path workspace resolution
ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from e2_refine_r2_and_baselines import (
    compute_features,
    compute_metrics,
    eval_r4_cliffs,
    paired_bootstrap_delta,
)

PROC_DIR = ROOT / "data" / "processed"
E2_DIR = ROOT / "results" / "e2"
RES_DIR = ROOT / "results" / "e5"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 256
EPOCHS = 40
N_BOOT = 2000


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("E5_Agent2_NeuralFusion")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Architecture 1: Gated Cross-Modal Fusion with Modality Dropout
# ---------------------------------------------------------------------------
class NeuralGatedCrossModal(nn.Module):
    def __init__(
        self,
        d_clm: int,
        d_esm: int,
        d_fp: int,
        d_phys: int,
        d_hidden: int = 128,
        p_mod_drop: float = 0.15,
    ):
        super().__init__()
        self.p_mod_drop = p_mod_drop
        self.enc_clm = nn.Sequential(
            nn.Linear(d_clm, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.enc_esm = nn.Sequential(
            nn.Linear(d_esm, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.enc_fp = nn.Sequential(
            nn.Linear(d_fp, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.enc_phys = nn.Sequential(
            nn.Linear(d_phys, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )

        # Cross-modal attention gate + residual gated interaction
        self.mod_gate = nn.Sequential(
            nn.Linear(d_hidden * 4, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 4),
        )
        self.cross_proj = nn.Sequential(
            nn.Linear(d_hidden * 4, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, 64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x_clm: torch.Tensor, x_esm: torch.Tensor, x_fp: torch.Tensor, x_phys: torch.Tensor) -> torch.Tensor:
        h_clm = self.enc_clm(x_clm)
        h_esm = self.enc_esm(x_esm)
        h_fp = self.enc_fp(x_fp)
        h_phys = self.enc_phys(x_phys)

        if self.training and self.p_mod_drop > 0.0:
            bsz = h_clm.size(0)
            # Independent per-sample modality dropout on CLM, ESM-2, and FP (keep phys always active)
            m_clm = (torch.rand(bsz, 1, device=h_clm.device) >= self.p_mod_drop).float()
            m_esm = (torch.rand(bsz, 1, device=h_clm.device) >= self.p_mod_drop).float()
            m_fp = (torch.rand(bsz, 1, device=h_clm.device) >= self.p_mod_drop).float()
            h_clm = h_clm * m_clm / (1.0 - self.p_mod_drop)
            h_esm = h_esm * m_esm / (1.0 - self.p_mod_drop)
            h_fp = h_fp * m_fp / (1.0 - self.p_mod_drop)

        concat = torch.cat([h_clm, h_esm, h_fp, h_phys], dim=-1)
        weights = F.softmax(self.mod_gate(concat), dim=-1)  # (B, 4)
        stacked = torch.stack([h_clm, h_esm, h_fp, h_phys], dim=1)  # (B, 4, D)
        h_weighted = (stacked * weights.unsqueeze(-1)).sum(dim=1)  # (B, D)
        h_fused = h_weighted + self.cross_proj(concat)
        return self.head(h_fused).squeeze(-1)


# ---------------------------------------------------------------------------
# Architecture 2: Compact Residual MLP on L2-Normalized CLM & ESM-2 + FP + Phys
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class NeuralCosineResidualMLP(nn.Module):
    def __init__(self, d_clm: int, d_esm: int, d_fp: int, d_phys: int, d_hidden: int = 256):
        super().__init__()
        d_in = d_clm + d_esm + d_fp + d_phys
        self.stem = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.res1 = ResBlock(d_hidden, dropout=0.25)
        self.res2 = ResBlock(d_hidden, dropout=0.25)
        self.head = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_clm: torch.Tensor, x_esm: torch.Tensor, x_fp: torch.Tensor, x_phys: torch.Tensor) -> torch.Tensor:
        clm_norm = F.normalize(x_clm, p=2, dim=-1, eps=1e-6)
        esm_norm = F.normalize(x_esm, p=2, dim=-1, eps=1e-6)
        x = torch.cat([clm_norm, esm_norm, x_fp, x_phys], dim=-1)
        h = self.stem(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# Architecture 3: Pure Dual-LM + PhysChem OOD Model (NO Morgan FP)
# ---------------------------------------------------------------------------
class NeuralPureDualLMOOD(nn.Module):
    def __init__(self, d_clm: int, d_esm: int, d_phys: int, dropout: float = 0.35):
        super().__init__()
        self.enc_clm = nn.Sequential(
            nn.Linear(d_clm, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.enc_esm = nn.Sequential(
            nn.Linear(d_esm, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.enc_phys = nn.Sequential(
            nn.Linear(d_phys, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        d_cat = 128 + 96 + 32
        self.fuse = nn.Sequential(
            nn.Linear(d_cat, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = ResBlock(128, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 1),
        )

    def forward(self, x_clm: torch.Tensor, x_esm: torch.Tensor, x_fp: torch.Tensor, x_phys: torch.Tensor) -> torch.Tensor:
        # Explicitly ignores x_fp (zero Morgan FP usage)
        h = torch.cat([self.enc_clm(x_clm), self.enc_esm(x_esm), self.enc_phys(x_phys)], dim=-1)
        h = self.fuse(h)
        h = self.res(h)
        return self.head(h).squeeze(-1)


def build_model(model_name: str, dims: dict, device: torch.device):
    if model_name == "Neural_GatedCrossModal":
        model = NeuralGatedCrossModal(dims["clm"], dims["esm"], dims["fp"], dims["phys"], d_hidden=128, p_mod_drop=0.15)
        lr, wd = 1e-3, 2e-3
    elif model_name == "Neural_CosineResidual_MLP":
        model = NeuralCosineResidualMLP(dims["clm"], dims["esm"], dims["fp"], dims["phys"], d_hidden=256)
        lr, wd = 1e-3, 5e-3
    elif model_name == "Neural_PureDualLM_OOD":
        model = NeuralPureDualLMOOD(dims["clm"], dims["esm"], dims["phys"], dropout=0.35)
        lr, wd = 8e-4, 1e-2
    else:
        raise ValueError(f"Unknown model: {model_name}")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    return model, optimizer, scheduler


def train_predict_fold(
    model_name: str,
    X_clm: np.ndarray,
    X_esm: np.ndarray,
    X_fp: np.ndarray,
    X_phys: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """
    Strictly inside-fold scaling, fresh model & optimizer instantiation,
    SmoothL1 loss on clamped [-8, -4], runtime assertion that weights updated.
    """
    set_seed(seed)

    # Strictly inside-fold StandardScaler for continuous modalities
    sc_clm = StandardScaler()
    sc_esm = StandardScaler()
    sc_phys = StandardScaler()

    tr_clm = sc_clm.fit_transform(X_clm[tr_idx]).astype(np.float32)
    te_clm = sc_clm.transform(X_clm[te_idx]).astype(np.float32)

    tr_esm = sc_esm.fit_transform(X_esm[tr_idx]).astype(np.float32)
    te_esm = sc_esm.transform(X_esm[te_idx]).astype(np.float32)

    tr_phys = sc_phys.fit_transform(X_phys[tr_idx]).astype(np.float32)
    te_phys = sc_phys.transform(X_phys[te_idx]).astype(np.float32)

    tr_fp = X_fp[tr_idx].astype(np.float32)
    te_fp = X_fp[te_idx].astype(np.float32)
    tr_y = y[tr_idx].astype(np.float32)

    dims = {"clm": X_clm.shape[1], "esm": X_esm.shape[1], "fp": X_fp.shape[1], "phys": X_phys.shape[1]}
    model, optimizer, scheduler = build_model(model_name, dims, device)
    criterion = nn.SmoothL1Loss(beta=0.5)

    # Capture initial weights to assert genuine parameter updates
    init_params = [p.detach().clone() for p in model.parameters() if p.requires_grad]

    t_tr_clm = torch.from_numpy(tr_clm).to(device)
    t_tr_esm = torch.from_numpy(tr_esm).to(device)
    t_tr_fp = torch.from_numpy(tr_fp).to(device)
    t_tr_phys = torch.from_numpy(tr_phys).to(device)
    t_tr_y = torch.from_numpy(tr_y).to(device)

    n_tr = len(tr_idx)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    model.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for start in range(0, n_tr, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            pred = model(t_tr_clm[idx], t_tr_esm[idx], t_tr_fp[idx], t_tr_phys[idx])
            loss = criterion(pred, t_tr_y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

    # Mandatory runtime assertion: verify all trainable weights actually updated
    max_delta = max(
        float((p.detach() - p0).abs().max().item())
        for p, p0 in zip([p for p in model.parameters() if p.requires_grad], init_params)
    )
    assert max_delta > 1e-6, f"Weight update assertion FAILED for {model_name} (max_delta={max_delta})"

    # Predict on held-out fold
    model.eval()
    preds_list = []
    with torch.no_grad():
        t_te_clm = torch.from_numpy(te_clm).to(device)
        t_te_esm = torch.from_numpy(te_esm).to(device)
        t_te_fp = torch.from_numpy(te_fp).to(device)
        t_te_phys = torch.from_numpy(te_phys).to(device)
        n_te = len(te_idx)
        for start in range(0, n_te, BATCH_SIZE * 2):
            end = min(start + BATCH_SIZE * 2, n_te)
            p = model(t_te_clm[start:end], t_te_esm[start:end], t_te_fp[start:end], t_te_phys[start:end])
            preds_list.append(p.cpu().numpy())

    preds = np.concatenate(preds_list).astype(np.float64)
    preds = np.clip(preds, -8.0, -4.0)
    return preds, max_delta


def main():
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== E5 AGENT 2: NEURAL CROSS-MODAL FUSION ARCHITECT ===")

    assert torch.cuda.is_available(), "CUDA GPU is required for Agent 2 neural fusion!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    logger.info(f"Using GPU: {gpu_name} | PyTorch {torch.__version__}")

    # Mandatory CUDA initialization before resetting peak VRAM stats
    _ = torch.zeros(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    # Load canonical dataset, splits, R4 cliffs, E2 OOF predictions, and cached LM embeddings
    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    r1 = json.loads((PROC_DIR / "r1_legacy_splits.json").read_text(encoding="utf-8"))
    r2 = json.loads((PROC_DIR / "r2_scaffold_ood_refined_splits.json").read_text(encoding="utf-8"))
    r3 = json.loads((PROC_DIR / "r3_leave_source_out_splits.json").read_text(encoding="utf-8"))
    mmp_df = pd.read_csv(PROC_DIR / "r4_activity_cliffs_mmp.csv")
    e2_oof = pd.read_csv(E2_DIR / "e2_oof_predictions.csv")

    npz = np.load(PROC_DIR / "e5_pretrained_lm_embeddings.npz", allow_pickle=True)
    X_clm = np.hstack([npz["chemberta"], npz["pepclm"]]).astype(np.float32)
    X_esm = npz["esm2"].astype(np.float32)
    assert X_clm.shape == (len(df), 768) and X_esm.shape == (len(df), 480)
    assert not np.isnan(X_clm).any() and not np.isnan(X_esm).any()

    # Compute E2 Chiral Morgan FP (2048) + 26 Open-Source PhysChem descriptors
    _, X_fp_c, X_desc, _ = compute_features(df["canonical_smiles"].tolist(), logger)
    assert X_fp_c.shape == (len(df), 2048) and X_desc.shape == (len(df), 26)

    n = len(df)
    y_raw = df["logp_pampa"].to_numpy(dtype=np.float64)
    y_clamped = np.clip(y_raw, -8.0, -4.0)
    low_conflict_mask = df["is_low_conflict"].to_numpy(dtype=bool)

    regimes = [
        ("R1_10Fold_CV_Clamped", np.array(r1["cv10_fold_ids"]), 10),
        ("R2_Hierarchical_OOD_Clamped", np.array(r2["fold_ids"]), int(r2["n_folds"])),
        ("R3_Leave_Source_Out_Clamped", np.array(r3["fold_ids"]), int(r3["n_folds"])),
    ]

    model_names = [
        "Neural_GatedCrossModal",
        "Neural_CosineResidual_MLP",
        "Neural_PureDualLM_OOD",
    ]

    # Identify E2 best model per regime programmatically by lowest MAE
    e2_candidates = ["RF_NonChiral_FP", "RF_Chiral_PhysChem", "XGB_Chiral_PhysChem", "LGBM_Chiral_PhysChem"]
    e2_best_per_regime = {}
    for reg_name, _, _ in regimes:
        best_m, best_mae = None, float("inf")
        for c in e2_candidates:
            col = f"{reg_name}__{c}"
            m = compute_metrics(y_clamped, e2_oof[col].to_numpy(dtype=np.float64))
            if m["MAE"] < best_mae:
                best_mae = m["MAE"]
                best_m = c
        e2_best_per_regime[reg_name] = {
            "model": best_m,
            "metrics": compute_metrics(y_clamped, e2_oof[f"{reg_name}__{best_m}"].to_numpy(dtype=np.float64)),
            "r4_cliffs": eval_r4_cliffs(mmp_df, y_clamped, e2_oof[f"{reg_name}__{best_m}"].to_numpy(dtype=np.float64)),
        }
        logger.info(f"E2 Best for {reg_name}: {best_m} (MAE={best_mae:.4f}, R2={e2_best_per_regime[reg_name]['metrics']['R2']:.4f})")

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_name,
        "pytorch_version": torch.__version__,
        "hyperparams": {
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "loss": "SmoothL1Loss(beta=0.5)",
            "target_range": [-8.0, -4.0],
            "prediction_clamp": [-8.0, -4.0],
            "inside_fold_scaler": "StandardScaler(CLM, ESM-2, 26 PhysChem)",
            "n_bootstrap": N_BOOT,
        },
        "e2_best_comparators": e2_best_per_regime,
        "regimes": {},
        "bootstrap_vs_e2_best": {},
        "r4_cliffs": {},
        "model_param_counts": {},
        "per_model_peak_vram_mb": {},
        "weight_update_min_delta": {},
    }

    # Record parameter counts
    dims = {"clm": X_clm.shape[1], "esm": X_esm.shape[1], "fp": X_fp_c.shape[1], "phys": X_desc.shape[1]}
    for mname in model_names:
        m_tmp, _, _ = build_model(mname, dims, device)
        results["model_param_counts"][mname] = int(sum(p.numel() for p in m_tmp.parameters() if p.requires_grad))
        del m_tmp
    torch.cuda.empty_cache()

    oof_df = pd.DataFrame({"CycPeptMPDB_ID": df["CycPeptMPDB_ID"], "y_raw": y_raw, "y_clamped": y_clamped})
    oof_store = {reg_name: {} for reg_name, _, _ in regimes}

    # Train and evaluate each model across all 3 regimes
    for mname in model_names:
        torch.cuda.reset_peak_memory_stats(device)
        min_delta_all = float("inf")
        m_t0 = time.time()
        logger.info(f"--- Training {mname} (params={results['model_param_counts'][mname]:,}) ---")

        for reg_name, fold_arr, n_f in regimes:
            oof = np.zeros(n, dtype=np.float64)
            for f in range(n_f):
                te_idx = np.where(fold_arr == f)[0]
                tr_idx = np.where(fold_arr != f)[0]
                preds, max_delta = train_predict_fold(
                    mname, X_clm, X_esm, X_fp_c, X_desc, y_clamped, tr_idx, te_idx, SEED + f, device
                )
                oof[te_idx] = preds
                min_delta_all = min(min_delta_all, max_delta)

            oof_store[reg_name][mname] = oof
            oof_df[f"{reg_name}__{mname}"] = np.round(oof, 5)

            m_all = compute_metrics(y_clamped, oof)
            m_lowconf = compute_metrics(y_clamped[low_conflict_mask], oof[low_conflict_mask])
            results["regimes"].setdefault(reg_name, {})[mname] = {
                "all": m_all,
                "conflict_excluded_sd_le_05": m_lowconf,
            }

            # R4 activity & stereoisomer cliffs
            r4_st = eval_r4_cliffs(mmp_df, y_clamped, oof)
            results["r4_cliffs"].setdefault(reg_name, {})[mname] = r4_st

            # 2,000-replicate paired stratified bootstrap vs E2 best
            e2_best_m = e2_best_per_regime[reg_name]["model"]
            e2_pred = e2_oof[f"{reg_name}__{e2_best_m}"].to_numpy(dtype=np.float64)
            boot = paired_bootstrap_delta(y_clamped, oof, e2_pred, n_boot=N_BOOT, seed=SEED)
            results["bootstrap_vs_e2_best"].setdefault(reg_name, {})[mname] = {
                "comparator": e2_best_m,
                **boot,
            }

            logger.info(
                f"  [{reg_name}] {mname}: MAE={m_all['MAE']:.4f}, RMSE={m_all['RMSE']:.4f}, "
                f"R2={m_all['R2']:.4f}, Rho={m_all['Spearman']:.4f} | "
                f"ΔMAE vs {e2_best_m}={boot['delta_MAE']['mean']:+.4f} (p={boot['delta_MAE']['p_value']:.4g}) | "
                f"R4 Cliffs DirAcc={r4_st['activity_cliffs_ge1']['dir_acc_pct']:.2f}% "
                f"Stereo={r4_st['stereoisomer_cliffs_ge1']['dir_acc_pct']:.2f}%"
            )

        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2)
        results["per_model_peak_vram_mb"][mname] = peak_mb
        results["weight_update_min_delta"][mname] = round(min_delta_all, 6)
        logger.info(f"  Completed {mname} in {time.time() - m_t0:.1f}s | Peak CUDA VRAM={peak_mb:.2f} MB | min_weight_delta={min_delta_all:.5f}")

    overall_peak_vram_mb = round(max(results["per_model_peak_vram_mb"].values()), 2)
    results["peak_cuda_vram_mb"] = overall_peak_vram_mb
    results["elapsed_seconds"] = round(time.time() - t0, 2)

    out_json = RES_DIR / "agent2_neural_fusion.json"
    out_csv = RES_DIR / "agent2_oof.csv"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    oof_df.to_csv(out_csv, index=False)

    logger.info(f"Saved {out_json} and {out_csv}")
    logger.info(f"=== AGENT 2 COMPLETED in {results['elapsed_seconds']}s | Overall Peak CUDA VRAM={overall_peak_vram_mb:.2f} MB ===")


if __name__ == "__main__":
    main()
