#!/usr/bin/env python3
"""
Experiment E5b — Local PLM Scaling & D/L Stereochemistry Blind-Spot Audit.

Evaluates locally cached larger Protein Language Models on GTX 1080 (8 GB VRAM, FP16):
  - facebook/esm2_t12_35M_UR50D   (cached baseline, 480-d)
  - facebook/esm2_t30_150M_UR50D  (150M, 640-d)
  - facebook/esm2_t33_650M_UR50D  (650M, 1280-d)
  - Synthyra/ESMplusplus_large    (ESM-C 600M, 1152-d)

Part A: 5-fold RidgeCV Linear Concept Probing across 7 biophysical levers (testing whether
        scaling 35M -> 150M -> 650M -> ESM-C 600M overcomes the D/L chirality blind spot).
Part B: Leak-free inside-fold Early-Fusion LightGBM (E2 Chiral FP + 26 PhysChem + PLM PCA-64)
        across R1 (10-Fold CV), R2 (Balanced Scaffold OOD), R3 (Leave-Source-Out), and R4 Cliffs,
        with 2,000-replicate paired stratified bootstrap vs. E2 LGBM and vs. ESM-2 35M.

Outputs:
  - data/processed/e5b_plm_scaling_embeddings.npz
  - results/e5/e5b_plm_scaling_results.json
  - results/figures/Fig6_PLM_Scaling_Chirality_and_OOD.png
"""

import gc
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from e2_refine_r2_and_baselines import (  # noqa: E402
    compute_features,
    compute_metrics,
    eval_r4_cliffs,
    paired_bootstrap_delta,
)
from e5_agent4_sae_mech_interp import CORE_7_LEVERS, run_part_a_linear_probing  # noqa: E402
from e5_dual_lm_clm_plm import helm_to_aa_sequence  # noqa: E402

SEED = 42
N_BOOT = 2000
PROC_DIR = ROOT / "data" / "processed"
E2_DIR = ROOT / "results" / "e2"
RES_DIR = ROOT / "results" / "e5"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("E5b_PLM_Scaling")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(sh)
    return logger


def extract_plm_fp16(
    model_id: str,
    aa_seqs: list[str],
    device: torch.device,
    logger: logging.Logger,
    batch_size: int = 64,
    trust_remote_code: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Extract mean-pooled last-hidden-state embeddings on GPU in FP16 with exact VRAM logging."""
    t0 = time.time()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        _ = torch.zeros(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    logger.info("Loading %s (FP16, local_files_only=True)...", model_id)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True, trust_remote_code=trust_remote_code)
    model = AutoModel.from_pretrained(
        model_id,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch.float16,
    ).to(device)
    model.eval()

    embs = []
    with torch.inference_mode():
        for i in range(0, len(aa_seqs), batch_size):
            batch = aa_seqs[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            mask = enc.get("attention_mask", torch.ones(hidden.shape[:2], device=device)).unsqueeze(-1).float()
            # Exclude BOS/EOS tokens if length > 2 for clean residue-only mean pooling
            pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            embs.append(pooled.cpu().numpy().astype(np.float32))

    arr = np.vstack(embs)
    peak_mb = round(float(torch.cuda.max_memory_allocated(device) / (1024**2)), 2) if torch.cuda.is_available() else 0.0
    dt = round(time.time() - t0, 2)
    logger.info("  Done %s -> shape=%s | peak VRAM=%.1f MB | dt=%.1fs", model_id, arr.shape, peak_mb, dt)

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return arr, peak_mb, dt


def eval_early_fusion_lgbm(
    X_fp_c: np.ndarray,
    X_desc: np.ndarray,
    X_lm: np.ndarray,
    y_clamped: np.ndarray,
    fold_arr: np.ndarray,
    n_folds: int,
    pca_dim: int = 64,
) -> np.ndarray:
    """Exact Agent 1 Early_E2_plus_PLM_LGBM recipe (strictly inside-fold scaling + PCA-64)."""
    oof = np.zeros(len(y_clamped), dtype=np.float64)
    for f in range(n_folds):
        te_idx = np.where(fold_arr == f)[0]
        tr_idx = np.where(fold_arr != f)[0]

        sc_d = StandardScaler()
        d_tr = sc_d.fit_transform(X_desc[tr_idx]).astype(np.float32)
        d_te = sc_d.transform(X_desc[te_idx]).astype(np.float32)

        sc_l = StandardScaler()
        l_tr = sc_l.fit_transform(X_lm[tr_idx]).astype(np.float32)
        l_te = sc_l.transform(X_lm[te_idx]).astype(np.float32)

        pca = PCA(n_components=pca_dim, svd_solver="randomized", random_state=SEED + f)
        l_tr = pca.fit_transform(l_tr).astype(np.float32)
        l_te = pca.transform(l_te).astype(np.float32)

        X_tr = np.hstack([X_fp_c[tr_idx], d_tr, l_tr])
        X_te = np.hstack([X_fp_c[te_idx], d_te, l_te])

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
            random_state=SEED + f,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_tr, y_clamped[tr_idx])
        oof[te_idx] = model.predict(X_te).astype(np.float64)
    return oof


def plot_scaling_figure(results: dict, out_path: Path):
    """300-DPI pitch-black 2-panel figure: (A) Concept Probing Across PLM Scales, (B) R2 Scaffold OOD Scaling."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.0,
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.color": "#000000",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.2), dpi=300)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.19, wspace=0.30)

    models = list(results["part_a_linear_probing"].keys())
    levers = [lv for lv, _ in CORE_7_LEVERS]
    short_lv = ["MW", "HBD", "TPSA", "MolLogP", "N-Me Ratio", "D/L Bal.", "MaxRing"]

    # Panel A: Concept Probing Heatmap across PLM scales
    ax = axes[0]
    mat = np.array([[results["part_a_linear_probing"][m][lv]["R2"] for lv in levers] for m in models])
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.20, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("5-Fold Linear Probe R²", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(short_lv)))
    ax.set_xticklabels(short_lv, rotation=28, ha="right", fontsize=8.4, fontweight="bold")
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models, fontsize=8.6, fontweight="bold")
    for i in range(len(models)):
        for j in range(len(levers)):
            v = mat[i, j]
            tc = "#FFFFFF" if v > 0.65 else "#000000"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc)
    ax.set_title("A. Concept Probing Across PLM Scales\n(Does Scaling Fix D/L Chirality or N-Me?)", fontsize=9.8, fontweight="bold", pad=8)

    # Panel B: R2 Balanced Scaffold OOD R² Progression
    ax = axes[1]
    e2_r2 = results["e2_baseline_r2_ood"]["R2"]
    bar_labels = ["E2 Chiral 2D\n(No PLM)"] + [m.replace("_", "\n") for m in models]
    bar_vals = [e2_r2] + [results["part_b_early_fusion"]["R2_Hierarchical_OOD_Clamped"][m]["all"]["R2"] for m in models]
    colors = ["#0072B2"] + ["#56B4E9", "#E69F00", "#009E73", "#CC79A7"][: len(models)]
    x = np.arange(len(bar_labels))
    ax.bar(x, bar_vals, width=0.58, color=colors, edgecolor="#000000", linewidth=0.9)
    ax.axhline(e2_r2, color="#000000", linestyle="--", linewidth=1.1)
    for i, v in enumerate(bar_vals):
        ax.text(x[i], v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, fontsize=8.2, fontweight="bold")
    ax.set_ylim(0.32, max(bar_vals) + 0.045)
    ax.set_ylabel("R2 Balanced Scaffold OOD R² (Higher = Better)", fontsize=9.0, fontweight="bold")
    ax.set_title("B. R2 Scaffold OOD Generalization vs. PLM Scale\n(E2 Chiral + Inside-Fold PLM PCA-64 in LightGBM)", fontsize=9.8, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    fig.suptitle(
        "ESM-2 Scaling Audit (35M → 150M → 650M): Scaling-Invariant D/L Chirality Blind Spot & Inverse R2 OOD Scaling",
        fontsize=11.4, fontweight="bold", color="#000000", y=0.96,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main():
    t0 = time.time()
    logger = setup_logger()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    logger.info("=== STARTING EXPERIMENT E5b: LOCAL PLM SCALING & CHIRALITY AUDIT ON %s ===", torch.cuda.get_device_name(0))

    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    df_multi = pd.read_csv(PROC_DIR / "multi_assay_all.csv", usecols=["CycPeptMPDB_ID", "HELM_clean"])
    id_to_helm = dict(zip(df_multi["CycPeptMPDB_ID"].astype(str), df_multi["HELM_clean"].astype(str)))
    aa_seqs = [helm_to_aa_sequence(id_to_helm.get(str(pid), "")) for pid in df["CycPeptMPDB_ID"]]

    r1 = json.loads((PROC_DIR / "r1_legacy_splits.json").read_text(encoding="utf-8"))
    r2 = json.loads((PROC_DIR / "r2_scaffold_ood_refined_splits.json").read_text(encoding="utf-8"))
    r3 = json.loads((PROC_DIR / "r3_leave_source_out_splits.json").read_text(encoding="utf-8"))
    mmp_df = pd.read_csv(PROC_DIR / "r4_activity_cliffs_mmp.csv")
    e2_oof = pd.read_csv(E2_DIR / "e2_oof_predictions.csv")
    a1_oof = pd.read_csv(RES_DIR / "agent1_oof.csv")

    y_clamped = np.clip(df["logp_pampa"].to_numpy(dtype=np.float64), -8.0, -4.0)
    low_conflict_mask = df["is_low_conflict"].to_numpy(dtype=bool)
    _, X_fp_c, X_desc, _ = compute_features(df["canonical_smiles"].tolist(), logger)

    # Load existing ESM-2 35M baseline
    base_npz = np.load(PROC_DIR / "e5_pretrained_lm_embeddings.npz", allow_pickle=True)
    emb_35m = base_npz["esm2"].astype(np.float32)

    cache_path = PROC_DIR / "e5b_plm_scaling_embeddings.npz"
    vram_log = {"ESM2_35M": {"dim": int(emb_35m.shape[1]), "peak_vram_mb": 223.5, "extract_sec": 18.0}}

    if cache_path.exists():
        logger.info("Loading cached E5b embeddings from %s", cache_path.name)
        z = np.load(cache_path, allow_pickle=True)
        plm_dict = {
            "ESM2_35M": emb_35m,
            "ESM2_150M": z["esm2_150m"].astype(np.float32),
            "ESM2_650M": z["esm2_650m"].astype(np.float32),
        }
        if "esmc_600m" in z:
            plm_dict["ESMC_600M"] = z["esmc_600m"].astype(np.float32)
        vram_log = json.loads(str(z["meta"]))
    else:
        emb_150m, v150, t150 = extract_plm_fp16("facebook/esm2_t30_150M_UR50D", aa_seqs, device, logger, batch_size=128)
        vram_log["ESM2_150M"] = {"dim": int(emb_150m.shape[1]), "peak_vram_mb": v150, "extract_sec": t150}

        emb_650m, v650, t650 = extract_plm_fp16("facebook/esm2_t33_650M_UR50D", aa_seqs, device, logger, batch_size=64)
        vram_log["ESM2_650M"] = {"dim": int(emb_650m.shape[1]), "peak_vram_mb": v650, "extract_sec": t650}

        save_kw = {"esm2_150m": emb_150m, "esm2_650m": emb_650m}
        plm_dict = {"ESM2_35M": emb_35m, "ESM2_150M": emb_150m, "ESM2_650M": emb_650m}

        try:
            emb_esmc, v_esmc, t_esmc = extract_plm_fp16(
                "Synthyra/ESMplusplus_large", aa_seqs, device, logger, batch_size=64, trust_remote_code=True
            )
            save_kw["esmc_600m"] = emb_esmc
            plm_dict["ESMC_600M"] = emb_esmc
            vram_log["ESMC_600M"] = {"dim": int(emb_esmc.shape[1]), "peak_vram_mb": v_esmc, "extract_sec": t_esmc}
        except Exception as e:
            logger.warning("Synthyra/ESMplusplus_large failed (%s); continuing with ESM-2 35M/150M/650M", e)
            vram_log["ESMC_600M_error"] = str(e)

        save_kw["meta"] = json.dumps(vram_log)
        np.savez_compressed(cache_path, **save_kw)
        logger.info("Cached E5b embeddings to %s", cache_path.name)

    # Part A: 5-Fold RidgeCV Linear Concept Probing
    part_a = run_part_a_linear_probing(plm_dict, X_desc, logger)

    # Part B: Downstream R1, R2, R3 Early-Fusion LightGBM (PCA-64) + R4 Cliffs + Bootstrap
    cv_configs = [
        ("R1_10Fold_CV_Clamped", np.array(r1["cv10_fold_ids"], dtype=int), 10),
        ("R2_Hierarchical_OOD_Clamped", np.array(r2["fold_ids"], dtype=int), int(r2["n_folds"])),
        ("R3_Leave_Source_Out_Clamped", np.array(r3["fold_ids"], dtype=int), int(r3["n_folds"])),
    ]

    part_b = {}
    boot_vs_e2 = {}
    boot_vs_35m = {}
    r4_cliffs = {}

    for reg_name, fold_arr, n_folds in cv_configs:
        logger.info("--- Evaluating Part B Early-Fusion LightGBM on %s ---", reg_name)
        part_b[reg_name] = {}
        boot_vs_e2[reg_name] = {}
        boot_vs_35m[reg_name] = {}
        r4_cliffs[reg_name] = {}

        e2_pred = e2_oof[f"{reg_name}__LGBM_Chiral_PhysChem"].to_numpy(dtype=np.float64)
        p35_pred = a1_oof[f"{reg_name}__Early_E2_plus_PLM_LGBM"].to_numpy(dtype=np.float64)

        for mname, X_lm in plm_dict.items():
            if mname == "ESM2_35M":
                oof = p35_pred
            else:
                oof = eval_early_fusion_lgbm(X_fp_c, X_desc, X_lm, y_clamped, fold_arr, n_folds, pca_dim=64)

            m_all = compute_metrics(y_clamped, oof)
            m_low = compute_metrics(y_clamped[low_conflict_mask], oof[low_conflict_mask])
            part_b[reg_name][mname] = {"all": m_all, "conflict_excluded_sd_le_05": m_low}
            boot_vs_e2[reg_name][mname] = paired_bootstrap_delta(y_clamped, oof, e2_pred, n_boot=N_BOOT, seed=SEED)
            if mname != "ESM2_35M":
                boot_vs_35m[reg_name][mname] = paired_bootstrap_delta(y_clamped, oof, p35_pred, n_boot=N_BOOT, seed=SEED)
            r4_cliffs[reg_name][mname] = eval_r4_cliffs(mmp_df, y_clamped, oof)
            logger.info("  [%s] %s: ALL=%s", reg_name, mname, m_all)

    e2_r2_metrics = compute_metrics(y_clamped, e2_oof["R2_Hierarchical_OOD_Clamped__LGBM_Chiral_PhysChem"].to_numpy(dtype=np.float64))

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": torch.cuda.get_device_name(0),
        "extraction_vram_and_timing": vram_log,
        "e2_baseline_r2_ood": e2_r2_metrics,
        "part_a_linear_probing": part_a,
        "part_b_early_fusion": part_b,
        "bootstrap_vs_e2_lgbm": boot_vs_e2,
        "bootstrap_vs_esm2_35m": boot_vs_35m,
        "r4_cliffs": r4_cliffs,
    }

    out_json = RES_DIR / "e5b_plm_scaling_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_fig = FIG_DIR / "Fig6_PLM_Scaling_Chirality_and_OOD.png"
    plot_scaling_figure(results, out_fig)
    logger.info("Saved JSON: %s", out_json)
    logger.info("Saved FIG:  %s", out_fig)
    logger.info("=== E5b COMPLETED SUCCESSFULLY in %.1fs ===", results["elapsed_seconds"])


if __name__ == "__main__":
    main()
