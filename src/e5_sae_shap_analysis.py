#!/usr/bin/env python3
"""
Experiment E5 — Exact Out-of-Fold TreeSHAP Attribution for Inside-Fold Top-K SAE Latents.

Replicates Agent 4's exact inside-fold Top-K SAE (d_in=1248, d_sae=2048, K=32) + LightGBM
pipeline across R1 (10-Fold ID), R2 (Balanced Scaffold OOD), and R3 (Leave-Source-Out OOD),
computing exact LightGBM TreeSHAP (`pred_contrib=True`) out-of-fold values for:
  1. E2_plus_SAE32_LGBM (Chiral Morgan FP + 26 PhysChem Descriptors + 32 Inside-Fold SAE Latents)
  2. E2_plus_RawPCA32_LGBM (Zero-SAE Control)
  3. E2_plus_RandProj32_LGBM (L2-Norm-Matched Random-Direction Control)

Also maps every fold-selected SAE latent strictly on training data to its dominant biophysical
concept (from the 26 descriptors) and measures directional error reduction (how often SAE SHAP
pushes predictions closer to experimental logP_PAMPA compared to E2 alone).

Outputs:
  - results/e5/e5_sae_shap_analysis.json
  - results/figures/Fig5_SAE_TreeSHAP_Attribution.png (300 DPI, pitch-black #000000 typography)
"""

import json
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

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from e2_refine_r2_and_baselines import compute_features, compute_metrics  # noqa: E402
from e5_agent4_sae_mech_interp import (  # noqa: E402
    DESC_NAMES,
    SEED,
    encode_sae,
    train_topk_sae,
)

PROC_DIR = ROOT / "data" / "processed"
E2_DIR = ROOT / "results" / "e2"
RES_DIR = ROOT / "results" / "e5"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fit_lgbm_with_shap(
    X_fp_tr: np.ndarray,
    X_desc_tr: np.ndarray,
    F_extra_tr: np.ndarray,
    y_tr: np.ndarray,
    X_fp_te: np.ndarray,
    X_desc_te: np.ndarray,
    F_extra_te: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Train fresh LightGBM matching Agent 4 exactly and return (preds, exact TreeSHAP matrix)."""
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
    preds = model.predict(X_te).astype(np.float64)
    # Exact TreeSHAP: shape (n_test, n_features + 1), last column is expected base value
    shap_vals = model.predict(X_te, pred_contrib=True).astype(np.float64)
    return preds, shap_vals


def concept_family(desc_name: str) -> str:
    """Group the 26 descriptors into clear biophysical permeability concept families."""
    if desc_name in ("N_Me_count", "N_methyl_amide_ratio"):
        return "N-Methylation\n(Backbone Shielding)"
    if desc_name in ("Amide_NH_count", "HBD"):
        return "Unshielded Amide NH\n& H-Bond Donors"
    if desc_name in ("HallKierAlpha", "BertzCT", "Chi0v", "Chi1v", "Kappa1", "Kappa2"):
        return "Electronic / Topological\nComplexity (HallKier/Bertz)"
    if desc_name in ("MaxRingSize", "NumRings", "NumAliphaticRings", "NumAromaticRings", "RotBonds", "FractionCSP3"):
        return "Macrocycle Ring Size\n& Flexibility"
    if desc_name in ("MolLogP", "MolMR", "TPSA", "TPSA_div_LabuteASA", "HBA"):
        return "Lipophilicity & Polar\nSurface Area (LogP/TPSA)"
    if desc_name in ("MW", "HeavyAtoms", "LabuteASA", "MW_div_LabuteASA"):
        return "Molecular Size\n(MW / Surface Area)"
    if desc_name == "D/L_stereochemical_balance":
        return "D/L Stereochemical\nBalance"
    return desc_name


def generate_shap_figure(summary: dict, out_path: Path):
    """Create 3-panel 300-DPI Nature-quality pitch-black (#000000) TreeSHAP figure."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.0,
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.color": "#000000",
        "legend.edgecolor": "#000000",
        "legend.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=300)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.17, wspace=0.50)

    # Colorblind-safe Okabe-Ito palette
    C_BLUE = "#0072B2"
    C_TEAL = "#009E73"
    C_ORANGE = "#D55E00"
    C_GOLD = "#E69F00"
    C_PURPLE = "#CC79A7"

    # ------------------------------------------------------------------
    # Panel A: Feature-Group Out-of-Fold TreeSHAP Share (%) Across R1/R2/R3
    # ------------------------------------------------------------------
    ax = axes[0]
    reg_keys = ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]
    reg_labels = ["R1\n10-Fold ID", "R2\nScaffold OOD", "R3\nLeave-Src OOD"]
    x = np.arange(len(reg_keys))
    w = 0.52

    fp_shares = [summary["regimes"][r]["sae32"]["group_shap_share_pct"]["Chiral_Morgan_FP"] for r in reg_keys]
    desc_shares = [summary["regimes"][r]["sae32"]["group_shap_share_pct"]["PhysChem_26_Desc"] for r in reg_keys]
    sae_shares = [summary["regimes"][r]["sae32"]["group_shap_share_pct"]["SAE_32_Latents"] for r in reg_keys]

    n_fp_lbl = summary["feature_dims"]["Chiral_Morgan_FP"]
    p1 = ax.bar(x, fp_shares, width=w, color=C_BLUE, edgecolor="#000000", linewidth=0.8, label=f"Chiral Morgan FP ({n_fp_lbl:,})")
    p2 = ax.bar(x, desc_shares, width=w, bottom=fp_shares, color=C_GOLD, edgecolor="#000000", linewidth=0.8, label="26 PhysChem Descriptors")
    b2 = np.array(fp_shares) + np.array(desc_shares)
    p3 = ax.bar(x, sae_shares, width=w, bottom=b2, color=C_TEAL, edgecolor="#000000", linewidth=0.8, label="32 Inside-Fold SAE Latents")

    for i in range(len(x)):
        ax.text(x[i], fp_shares[i] / 2, f"{fp_shares[i]:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#FFFFFF")
        ax.text(x[i], fp_shares[i] + desc_shares[i] / 2, f"{desc_shares[i]:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#000000")
        ax.text(x[i], b2[i] + sae_shares[i] / 2, f"{sae_shares[i]:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#FFFFFF")

    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Share of Total Out-of-Fold |TreeSHAP| (%)", fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 122)
    ax.set_title("A. OOF TreeSHAP Share by Feature Group", fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(loc="upper center", ncol=1, fontsize=7.6, frameon=True, framealpha=1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    # ------------------------------------------------------------------
    # Panel B: Top-12 Individual Features on R2 Scaffold OOD (Mean |SHAP|)
    # ------------------------------------------------------------------
    ax = axes[1]
    top_feats = summary["regimes"]["R2_Hierarchical_OOD_Clamped"]["sae32"]["top12_individual_features"]
    short_map = {"D/L_stereochemical_balance": "D/L_stereo_balance", "TPSA_div_LabuteASA": "TPSA/LabuteASA"}
    names = [short_map.get(f["display_name"], f["display_name"]) for f in top_feats][::-1]
    vals = [f["mean_abs_shap"] for f in top_feats][::-1]
    groups = [f["group"] for f in top_feats][::-1]
    colors = [C_TEAL if g == "SAE_32_Latents" else (C_GOLD if g == "PhysChem_26_Desc" else C_BLUE) for g in groups]

    y_pos = np.arange(len(names))
    ax.barh(y_pos, vals, color=colors, edgecolor="#000000", linewidth=0.7, height=0.72)
    max_v = max(vals) if vals else 0.1
    for i, v in enumerate(vals):
        ax.text(v + max_v * 0.02, y_pos[i], f"{v:.4f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#000000")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.0, fontweight="bold")
    ax.set_xlabel("Mean |TreeSHAP| (logP_PAMPA units)", fontsize=9.0, fontweight="bold")
    ax.set_xlim(0, max_v * 1.24)
    ax.set_title("B. Top-12 Features in R2 Scaffold OOD", fontsize=10.0, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.35, color="#000000")

    # ------------------------------------------------------------------
    # Panel C: Biophysical Concept Breakdown of SAE TreeSHAP (R2 vs R3)
    # ------------------------------------------------------------------
    ax = axes[2]
    r2_fam = summary["regimes"]["R2_Hierarchical_OOD_Clamped"]["sae32"]["sae_concept_family_shap"]
    r3_fam = summary["regimes"]["R3_Leave_Source_Out_Clamped"]["sae32"]["sae_concept_family_shap"]
    all_fams = sorted(
        set(r2_fam.keys()) | set(r3_fam.keys()),
        key=lambda k: r2_fam.get(k, {}).get("mean_abs_shap_sum", 0.0) + r3_fam.get(k, {}).get("mean_abs_shap_sum", 0.0),
    )
    y_f = np.arange(len(all_fams))
    h = 0.36
    v_r2 = [r2_fam.get(k, {}).get("mean_abs_shap_sum", 0.0) for k in all_fams]
    v_r3 = [r3_fam.get(k, {}).get("mean_abs_shap_sum", 0.0) for k in all_fams]

    ax.barh(y_f + h / 2, v_r2, height=h, color=C_TEAL, edgecolor="#000000", linewidth=0.7, label="R2 Scaffold OOD")
    ax.barh(y_f - h / 2, v_r3, height=h, color=C_ORANGE, edgecolor="#000000", linewidth=0.7, label="R3 Leave-Src OOD")

    max_f = max(max(v_r2, default=0.01), max(v_r3, default=0.01))
    for i in range(len(all_fams)):
        ax.text(v_r2[i] + max_f * 0.02, y_f[i] + h / 2, f"{v_r2[i]:.3f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color="#000000")
        ax.text(v_r3[i] + max_f * 0.02, y_f[i] - h / 2, f"{v_r3[i]:.3f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color="#000000")

    ax.set_yticks(y_f)
    ax.set_yticklabels(all_fams, fontsize=7.8, fontweight="bold")
    ax.set_xlabel("Summed SAE Mean |TreeSHAP| (logP units)", fontsize=9.0, fontweight="bold")
    ax.set_xlim(0, max_f * 1.28)
    ax.set_title("C. Biophysical Concepts Driving SAE SHAP", fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.35, color="#000000")

    fig.suptitle(
        "Out-of-Fold TreeSHAP Attribution of Inside-Fold Top-K SAE Latents in E2+SAE32 LightGBM",
        fontsize=12.0,
        fontweight="bold",
        color="#000000",
        y=0.96,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        _ = torch.zeros(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    print(f"=== E5 EXACT OUT-OF-FOLD TREESHAP ANALYSIS ON {device} ===", flush=True)

    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    r1 = json.loads((PROC_DIR / "r1_legacy_splits.json").read_text(encoding="utf-8"))
    r2 = json.loads((PROC_DIR / "r2_scaffold_ood_refined_splits.json").read_text(encoding="utf-8"))
    r3 = json.loads((PROC_DIR / "r3_leave_source_out_splits.json").read_text(encoding="utf-8"))
    e2_oof_df = pd.read_csv(E2_DIR / "e2_oof_predictions.csv")

    npz = np.load(PROC_DIR / "e5_pretrained_lm_embeddings.npz", allow_pickle=True)
    X_lm_concat = np.hstack([
        npz["chemberta"].astype(np.float32),
        npz["pepclm"].astype(np.float32),
        npz["esm2"].astype(np.float32),
    ])

    import logging
    logger = logging.getLogger("E5_SHAP")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler(sys.stdout))

    y_raw = df["logp_pampa"].to_numpy(dtype=np.float64)
    y_clamped = np.clip(y_raw, -8.0, -4.0)
    _, X_fp_c, X_desc, _ = compute_features(df["canonical_smiles"].tolist(), logger)
    n = len(y_clamped)
    n_fp = X_fp_c.shape[1]
    n_desc = X_desc.shape[1]
    n_ext = 32
    print(f"Feature dims: Chiral Morgan FP={n_fp}, PhysChem Desc={n_desc}, Extra SAE/Ctrl={n_ext}", flush=True)

    cv_configs = [
        ("R1_10Fold_CV_Clamped", np.array(r1["cv10_fold_ids"], dtype=int), 10),
        ("R2_Hierarchical_OOD_Clamped", np.array(r2["fold_ids"], dtype=int), int(r2["n_folds"])),
        ("R3_Leave_Source_Out_Clamped", np.array(r3["fold_ids"], dtype=int), int(r3["n_folds"])),
    ]

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "feature_dims": {"Chiral_Morgan_FP": n_fp, "PhysChem_26_Desc": n_desc, "SAE_32_Latents": n_ext},
        "regimes": {},
    }

    for reg_name, fold_arr, n_folds in cv_configs:
        print(f"\n--- Running Exact TreeSHAP on {reg_name} ({n_folds} folds) ---", flush=True)
        n_tot = n_fp + n_desc + n_ext

        oof_sae = np.zeros(n, dtype=np.float64)
        oof_pca = np.zeros(n, dtype=np.float64)
        oof_rnd = np.zeros(n, dtype=np.float64)

        shap_sae_oof = np.zeros((n, n_tot), dtype=np.float64)
        shap_pca_oof = np.zeros((n, n_tot), dtype=np.float64)
        shap_rnd_oof = np.zeros((n, n_tot), dtype=np.float64)

        # Track fold-level concept mapping for each of the 32 SAE ranks
        fam_abs_shap_accum = {}
        rank_concepts = {rank: [] for rank in range(n_ext)}
        sae_signed_sum_oof = np.zeros(n, dtype=np.float64)

        for f in range(n_folds):
            te_idx = np.where(fold_arr == f)[0]
            tr_idx = np.where(fold_arr != f)[0]
            y_tr = y_clamped[tr_idx]

            lm_scaler = StandardScaler()
            X_lm_tr_std = lm_scaler.fit_transform(X_lm_concat[tr_idx]).astype(np.float32)
            X_lm_te_std = lm_scaler.transform(X_lm_concat[te_idx]).astype(np.float32)

            sae_model, _ = train_topk_sae(
                X_lm_tr_std, d_sae=2048, k=32, epochs=50, batch_size=256, lr=1e-3, seed=SEED + f, device=device
            )
            Z_tr = encode_sae(sae_model, X_lm_tr_std, device=device)
            Z_te = encode_sae(sae_model, X_lm_te_std, device=device)

            yc = y_tr - y_tr.mean()
            yn = np.linalg.norm(yc) + 1e-12
            act = Z_tr.std(axis=0) > 1e-8
            r_tr = np.zeros(Z_tr.shape[1], dtype=np.float64)
            Zc = Z_tr[:, act] - Z_tr[:, act].mean(axis=0, keepdims=True)
            r_tr[act] = np.abs((Zc.T @ yc) / (np.linalg.norm(Zc, axis=0) * yn + 1e-12))
            top32 = np.argsort(r_tr)[::-1][:32]

            F_sae_tr, F_sae_te = Z_tr[:, top32], Z_te[:, top32]

            # Map each of the 32 training-fold SAE latents to its #1 biophysical descriptor (train only!)
            desc_tr = X_desc[tr_idx]
            dc = desc_tr - desc_tr.mean(axis=0, keepdims=True)
            dn = np.linalg.norm(dc, axis=0) + 1e-12
            fc = F_sae_tr - F_sae_tr.mean(axis=0, keepdims=True)
            fn = np.linalg.norm(fc, axis=0) + 1e-12
            corr_mat = (dc.T @ fc) / (dn[:, None] * fn[None, :])  # (26, 32)
            fold_top_desc = [DESC_NAMES[int(np.argmax(np.abs(corr_mat[:, j])))] for j in range(32)]
            for j, dname in enumerate(fold_top_desc):
                rank_concepts[j].append(dname)

            # Control 1: Zero-SAE PCA-32
            pca = PCA(n_components=32, random_state=SEED + f)
            F_pca_tr = pca.fit_transform(X_lm_tr_std).astype(np.float32)
            F_pca_te = pca.transform(X_lm_te_std).astype(np.float32)

            # Control 2: Matched Random-32
            rng = np.random.default_rng(SEED + 1000 + f)
            G = rng.standard_normal((X_lm_tr_std.shape[1], 32))
            Q, _ = np.linalg.qr(G)
            Q = Q.astype(np.float32)
            F_rnd_tr = X_lm_tr_std @ Q
            F_rnd_te = X_lm_te_std @ Q
            scale_factor = (np.linalg.norm(F_sae_tr, axis=0, keepdims=True) + 1e-8) / (
                np.linalg.norm(F_rnd_tr, axis=0, keepdims=True) + 1e-8
            )
            F_rnd_tr *= scale_factor
            F_rnd_te *= scale_factor

            # Fit & get exact TreeSHAP
            p_sae, sh_sae = fit_lgbm_with_shap(
                X_fp_c[tr_idx], X_desc[tr_idx], F_sae_tr, y_tr, X_fp_c[te_idx], X_desc[te_idx], F_sae_te, SEED + f
            )
            p_pca, sh_pca = fit_lgbm_with_shap(
                X_fp_c[tr_idx], X_desc[tr_idx], F_pca_tr, y_tr, X_fp_c[te_idx], X_desc[te_idx], F_pca_te, SEED + f
            )
            p_rnd, sh_rnd = fit_lgbm_with_shap(
                X_fp_c[tr_idx], X_desc[tr_idx], F_rnd_tr, y_tr, X_fp_c[te_idx], X_desc[te_idx], F_rnd_te, SEED + f
            )

            oof_sae[te_idx] = p_sae
            oof_pca[te_idx] = p_pca
            oof_rnd[te_idx] = p_rnd

            shap_sae_oof[te_idx] = sh_sae[:, :-1]
            shap_pca_oof[te_idx] = sh_pca[:, :-1]
            shap_rnd_oof[te_idx] = sh_rnd[:, :-1]

            # Accumulate concept-family |SHAP| weighted by test fold size
            sae_block = sh_sae[:, n_fp + n_desc : n_tot]  # (n_te, 32)
            sae_signed_sum_oof[te_idx] = sae_block.sum(axis=1)
            for j, dname in enumerate(fold_top_desc):
                fam = concept_family(dname)
                fam_abs_shap_accum[fam] = fam_abs_shap_accum.get(fam, 0.0) + float(np.abs(sae_block[:, j]).sum())

        # Verify metric parity with Agent 4
        m_sae = compute_metrics(y_clamped, oof_sae)
        m_pca = compute_metrics(y_clamped, oof_pca)
        m_rnd = compute_metrics(y_clamped, oof_rnd)
        print(f"  Parity Check {reg_name}: SAE32={m_sae} | PCA32={m_pca} | Rand32={m_rnd}", flush=True)

        # Group-level |SHAP| share (%)
        def summarize_shap_matrix(sh_mat: np.ndarray, extra_label: str) -> dict:
            mean_abs = np.mean(np.abs(sh_mat), axis=0)
            fp_sum = float(mean_abs[:n_fp].sum())
            desc_sum = float(mean_abs[n_fp : n_fp + n_desc].sum())
            ext_sum = float(mean_abs[n_fp + n_desc :].sum())
            tot = fp_sum + desc_sum + ext_sum + 1e-12
            return {
                "group_mean_abs_shap_sum": {
                    "Chiral_Morgan_FP": round(fp_sum, 4),
                    "PhysChem_26_Desc": round(desc_sum, 4),
                    extra_label: round(ext_sum, 4),
                    "total": round(tot, 4),
                },
                "group_shap_share_pct": {
                    "Chiral_Morgan_FP": round(100.0 * fp_sum / tot, 2),
                    "PhysChem_26_Desc": round(100.0 * desc_sum / tot, 2),
                    extra_label: round(100.0 * ext_sum / tot, 2),
                },
                "per_feature_mean_abs_shap": {
                    "Chiral_Morgan_FP_avg": round(fp_sum / n_fp, 6),
                    "PhysChem_26_Desc_avg": round(desc_sum / n_desc, 5),
                    f"{extra_label}_avg": round(ext_sum / n_ext, 5),
                },
            }

        sae_stat = summarize_shap_matrix(shap_sae_oof, "SAE_32_Latents")
        pca_stat = summarize_shap_matrix(shap_pca_oof, "RawPCA_32")
        rnd_stat = summarize_shap_matrix(shap_rnd_oof, "RandProj_32")

        # Top-12 individual features across all 1,082 features
        mean_abs_all = np.mean(np.abs(shap_sae_oof), axis=0)
        top_idx = np.argsort(mean_abs_all)[::-1][:15]
        top12_list = []
        for idx in top_idx[:12]:
            if idx < n_fp:
                grp = "Chiral_Morgan_FP"
                dname = f"MorganBit #{idx}"
            elif idx < n_fp + n_desc:
                grp = "PhysChem_26_Desc"
                dname = DESC_NAMES[idx - n_fp]
            else:
                grp = "SAE_32_Latents"
                rk = idx - (n_fp + n_desc)
                # Most common concept across folds for this rank
                top_c = pd.Series(rank_concepts[rk]).mode().iloc[0]
                dname = f"SAE Rank-{rk+1} ({top_c})"
            top12_list.append({
                "feature_idx": int(idx),
                "group": grp,
                "display_name": dname,
                "mean_abs_shap": round(float(mean_abs_all[idx]), 5),
                "share_of_total_pct": round(float(100.0 * mean_abs_all[idx] / (mean_abs_all.sum() + 1e-12)), 2),
            })

        # Also list top-5 SAE latents specifically
        sae_only = mean_abs_all[n_fp + n_desc :]
        sae_top_ranks = np.argsort(sae_only)[::-1][:8]
        top_sae_ranks = []
        for rk in sae_top_ranks:
            top_c = pd.Series(rank_concepts[rk]).mode().iloc[0]
            global_rank = int(np.sum(mean_abs_all > sae_only[rk]) + 1)
            top_sae_ranks.append({
                "sae_rank_slot": int(rk + 1),
                "global_rank_out_of_1082": global_rank,
                "modal_concept_across_folds": top_c,
                "mean_abs_shap": round(float(sae_only[rk]), 5),
            })

        # Concept-family breakdown (mean across all N molecules)
        fam_summary = {
            fam: {"mean_abs_shap_sum": round(val / n, 5)}
            for fam, val in sorted(fam_abs_shap_accum.items(), key=lambda kv: kv[1], reverse=True)
        }

        # Error-reduction analysis vs E2 LGBM baseline
        e2_oof = e2_oof_df[f"{reg_name}__LGBM_Chiral_PhysChem"].to_numpy(dtype=np.float64)
        abs_err_e2 = np.abs(y_clamped - e2_oof)
        abs_err_sae = np.abs(y_clamped - oof_sae)
        err_improvement = abs_err_e2 - abs_err_sae  # positive = SAE improved prediction
        pct_improved = float(100.0 * np.mean(err_improvement > 0))
        # Correlation between magnitude of SAE SHAP shift and error reduction on hard errors (|e2 err| > 0.5)
        hard_mask = abs_err_e2 >= 0.5
        hard_mae_e2 = float(abs_err_e2[hard_mask].mean())
        hard_mae_sae = float(abs_err_sae[hard_mask].mean())
        # Check directional alignment of summed SAE SHAP with true residual (y - e2_pred)
        true_resid = y_clamped - e2_oof
        r_shap_resid = float(np.corrcoef(sae_signed_sum_oof, true_resid)[0, 1])

        sae_stat["top12_individual_features"] = top12_list
        sae_stat["top8_sae_latents"] = top_sae_ranks
        sae_stat["sae_concept_family_shap"] = fam_summary
        sae_stat["error_attribution_vs_e2"] = {
            "pct_molecules_improved_over_e2": round(pct_improved, 2),
            "hard_errors_ge_0.5_count": int(hard_mask.sum()),
            "hard_errors_e2_MAE": round(hard_mae_e2, 4),
            "hard_errors_sae32_MAE": round(hard_mae_sae, 4),
            "hard_errors_delta_MAE": round(hard_mae_sae - hard_mae_e2, 4),
            "pearson_r_summed_sae_shap_vs_e2_residual": round(r_shap_resid, 4),
        }

        summary["regimes"][reg_name] = {
            "metrics": {"SAE32": m_sae, "RawPCA32": m_pca, "RandProj32": m_rnd},
            "sae32": sae_stat,
            "raw_pca32_control": pca_stat,
            "rand_proj32_control": rnd_stat,
        }
        print(
            f"  [TreeSHAP Share {reg_name}] FP={sae_stat['group_shap_share_pct']['Chiral_Morgan_FP']:.1f}%, "
            f"Desc={sae_stat['group_shap_share_pct']['PhysChem_26_Desc']:.1f}%, "
            f"SAE32={sae_stat['group_shap_share_pct']['SAE_32_Latents']:.1f}% "
            f"(vs PCA32={pca_stat['group_shap_share_pct']['RawPCA_32']:.1f}%, "
            f"Rand32={rnd_stat['group_shap_share_pct']['RandProj_32']:.1f}%)",
            flush=True,
        )

    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if torch.cuda.is_available() else 0.0
    summary["hardware"] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "peak_vram_mb": round(peak_vram, 2),
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    out_json = RES_DIR / "e5_sae_shap_analysis.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out_fig = FIG_DIR / "Fig5_SAE_TreeSHAP_Attribution.png"
    generate_shap_figure(summary, out_fig)
    print(f"\nSaved JSON: {out_json}", flush=True)
    print(f"Saved FIG:  {out_fig}", flush=True)
    print(f"DONE in {summary['hardware']['elapsed_seconds']}s (Peak VRAM: {peak_vram:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
