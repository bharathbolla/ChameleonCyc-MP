#!/usr/bin/env python3
"""
Generates enlarged, ultra-readable 2-top + 1-bottom (and 2-vertical) 300-DPI
pitch-black (#000000) figures specifically sized for ACS / JCIM Word manuscript layout
(JCIM_Manuscript_ChameleonCyc_MP_v2.docx) in manuscript/figures_v2/.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "manuscript" / "figures_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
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

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#D55E00"
C_GOLD = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#8C96A0"


def load_all():
    df = pd.read_csv(ROOT / "data" / "processed" / "pampa_canonical_audited.csv")
    df_conf = pd.read_csv(ROOT / "data" / "processed" / "pampa_interlab_conflicts.csv")
    e1 = json.loads((ROOT / "results" / "e1" / "e1_summary.json").read_text(encoding="utf-8"))
    e2 = json.loads((ROOT / "results" / "e2" / "e2_results.json").read_text(encoding="utf-8"))
    e3 = json.loads((ROOT / "results" / "e3" / "e3_results.json").read_text(encoding="utf-8"))
    e4 = json.loads((ROOT / "results" / "e4" / "e4_results.json").read_text(encoding="utf-8"))
    a1 = json.loads((ROOT / "results" / "e5" / "agent1_early_fusion.json").read_text(encoding="utf-8"))
    a2 = json.loads((ROOT / "results" / "e5" / "agent2_neural_fusion.json").read_text(encoding="utf-8"))
    a3 = json.loads((ROOT / "results" / "e5" / "agent3_meta_stacking.json").read_text(encoding="utf-8"))
    a4 = json.loads((ROOT / "results" / "e5" / "agent4_sae_results.json").read_text(encoding="utf-8"))
    e5b = json.loads((ROOT / "results" / "e5" / "e5b_plm_scaling_results.json").read_text(encoding="utf-8"))
    return df, df_conf, e1, e2, e3, e4, a1, a2, a3, a4, e5b


def gm(d):
    return d["all"] if isinstance(d, dict) and "all" in d else d


def make_fig1(df, df_conf, e1):
    """2-top + 1-bottom layout for Figure 1 (Data Hygiene)."""
    fig = plt.figure(figsize=(10.5, 8.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 0.95], hspace=0.38, wspace=0.28)

    # Panel A (Top-Left): PAMPA distribution & left-censoring
    ax = fig.add_subplot(gs[0, 0])
    y = df["logp_pampa"].to_numpy()
    bins = np.linspace(-10.0, -3.8, 42)
    ax.hist(y[y > -8.0], bins=bins, color=C_BLUE, edgecolor="#000000", linewidth=0.5, label="Uncensored (> −8.0)")
    ax.hist(y[y <= -8.0], bins=bins, color=C_ORANGE, edgecolor="#000000", linewidth=0.5, label=f"Left-Censored (≤ −8.0, n={e1['pampa_censored_le_neg8']})")
    ax.axvline(-8.0, color="#000000", linestyle="--", linewidth=1.4)
    ax.text(-8.15, 360, "LOD (−8.0)\n240 at −10.0", ha="right", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Experimental logP_PAMPA (cm/s)", fontweight="bold")
    ax.set_ylabel("Number of Cyclic Peptides", fontweight="bold")
    ax.set_title("A. PAMPA Distribution & Left-Censoring", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=1.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    # Panel B (Top-Right): Stereoisomer density
    ax = fig.add_subplot(gs[0, 1])
    n_tot = e1["pampa_unique_canonical"]
    n_flat = e1["pampa_unique_connectivity"]
    n_st = n_tot - n_flat
    vals = [n_flat, n_st, n_tot]
    lbls = ["Unique 2D\nConnectivity", "Stereoisomer /\nD–L Variants", "Total Unique\nPAMPA"]
    bars = ax.bar(np.arange(3), vals, width=0.55, color=[C_SKY, C_GOLD, C_BLUE], edgecolor="#000000", linewidth=0.9)
    for i, v in enumerate(vals):
        ax.text(i, v + 220, f"{v:,}\n({100*v/n_tot:.1f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(lbls, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 8200)
    ax.set_ylabel("Cyclic Peptide Count", fontweight="bold")
    ax.set_title("B. Stereoisomer Density in CycPeptMPDB", fontsize=10.2, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    # Panel C (Bottom-Wide): Inter-lab replicate noise floor
    ax = fig.add_subplot(gs[1, :])
    sds = df_conf["sd_logp"].dropna().to_numpy()
    ax.hist(sds, bins=22, color=C_PURPLE, edgecolor="#000000", linewidth=0.7)
    ax.axvline(e1["pampa_interlab_sd_mean_over_replicates"], color="#000000", linestyle="--", linewidth=1.6, label=f"Mean SD = {e1['pampa_interlab_sd_mean_over_replicates']:.3f} log units")
    ax.axvline(0.50, color=C_ORANGE, linestyle=":", linewidth=1.8, label=f"High-Conflict Threshold > 0.50 (n = {e1['pampa_high_conflict_sd_gt_05']})")
    ax.set_xlabel("Inter-Laboratory Standard Deviation Across Replicate Publications (log units)", fontweight="bold")
    ax.set_ylabel("Multi-Entry Peptide Count", fontweight="bold")
    ax.set_title("C. Inter-Laboratory Experimental Noise Floor (n = 40 Multi-Publication Peptides; Max Range = 2.46 log units)", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.6, frameon=True, framealpha=1.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    fig.suptitle("Figure 1. Pre-Flight Forensic Data Hygiene Audit of CycPeptMPDB (N = 6,889 PAMPA Peptides)", fontsize=11.6, fontweight="bold", y=0.96)
    fig.savefig(OUT_DIR / "Fig1_Data_Hygiene_v2.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def make_fig2(e2, e3, e4, a1, a2, a3, a4):
    """2-top + 1-bottom layout for Figure 2 (Cross-Regime Progression)."""
    fig = plt.figure(figsize=(11.4, 8.8), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 0.95], hspace=0.48, wspace=0.28)

    # Panel A (Top-Left): R1 10-Fold CV MAE
    ax = fig.add_subplot(gs[0, 0])
    lbls = ["CycPeptMP\n(2024)", "E2 RF\n(NonChiral)", "E2 XGB\n(Chiral 2D)", "E3 XGB\n(+RDKit 3D)", "E4 Hybrid\n(Ring+GBDT)", "E5 Meta\n(SmallMLP)", "E5 Meta\n(Huber)"]
    maes = [0.3520, gm(e2["regimes"]["R1_10Fold_CV_Clamped"]["RF_NonChiral_FP"])["MAE"], gm(e2["regimes"]["R1_10Fold_CV_Clamped"]["XGB_Chiral_PhysChem"])["MAE"], gm(e3["regimes"]["R1_10Fold_CV_Clamped"]["XGB_E3_Chameleon"])["MAE"], gm(e4["regimes"]["R1_10Fold_CV_Clamped"]["Hybrid_ChameleonCyc_GBDT"])["MAE"], gm(a3["regimes"]["R1_10Fold_CV_Clamped"]["metrics"]["Meta_SmallMLP"])["MAE"], gm(a3["regimes"]["R1_10Fold_CV_Clamped"]["metrics"]["Meta_Huber"])["MAE"]]
    r2s = [0.613, gm(e2["regimes"]["R1_10Fold_CV_Clamped"]["RF_NonChiral_FP"])["R2"], gm(e2["regimes"]["R1_10Fold_CV_Clamped"]["XGB_Chiral_PhysChem"])["R2"], gm(e3["regimes"]["R1_10Fold_CV_Clamped"]["XGB_E3_Chameleon"])["R2"], gm(e4["regimes"]["R1_10Fold_CV_Clamped"]["Hybrid_ChameleonCyc_GBDT"])["R2"], gm(a3["regimes"]["R1_10Fold_CV_Clamped"]["metrics"]["Meta_SmallMLP"])["R2"], gm(a3["regimes"]["R1_10Fold_CV_Clamped"]["metrics"]["Meta_Huber"])["R2"]]
    cols = [C_GRAY, C_SKY, C_BLUE, C_ORANGE, C_GOLD, C_TEAL, C_PURPLE]
    x = np.arange(len(lbls))
    ax.bar(x, maes, width=0.62, color=cols, edgecolor="#000000", linewidth=0.8)
    ax.axhline(0.3520, color="#000000", linestyle="--", linewidth=1.1)
    for i, (m, r) in enumerate(zip(maes, r2s)):
        y_off = 0.020 if i == 3 else 0.006
        ax.text(i, m + y_off, f"{m:.3f}\n({r:.2f})", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.3, fontweight="bold", rotation=32, ha="right")
    ax.set_ylim(0.24, 0.46)
    ax.set_ylabel("10-Fold CV MAE (log units, lower = better)", fontweight="bold")
    ax.set_title("A. Regime R1: 10-Fold Random CV (N = 6,889)", fontsize=10.0, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    # Panel B (Top-Right): R2 Balanced Scaffold OOD R²
    ax = fig.add_subplot(gs[0, 1])
    lbls2 = ["E2 RF\n(NonChiral)", "E3 XGB\n(+RDKit 3D)", "E5 Neural\n(GatedLM)", "E5 Meta\n(NNLS)", "E2 LGBM\n(Chiral 2D)", "E5 LGBM\n(+SAE-32)", "E5 Early\n(E2+ESM2)"]
    vals2 = [
        gm(e2["regimes"]["R2_Hierarchical_OOD_Clamped"]["RF_NonChiral_FP"])["R2"],
        gm(e3["regimes"]["R2_Hierarchical_OOD_Clamped"]["XGB_E3_Chameleon"])["R2"],
        gm(a2["regimes"]["R2_Hierarchical_OOD_Clamped"]["Neural_GatedCrossModal"])["R2"],
        gm(a3["regimes"]["R2_Hierarchical_OOD_Clamped"]["metrics"]["Meta_NNLS"])["R2"],
        gm(e2["regimes"]["R2_Hierarchical_OOD_Clamped"]["LGBM_Chiral_PhysChem"])["R2"],
        gm(a4["part_c_leakfree_benchmark"]["regimes"]["R2_Hierarchical_OOD_Clamped"]["E2_plus_SAE32_LGBM"])["R2"],
        gm(a1["regimes"]["R2_Hierarchical_OOD_Clamped"]["Early_E2_plus_PLM_LGBM"])["R2"],
    ]
    cols2 = [C_SKY, C_ORANGE, C_PURPLE, C_GOLD, C_BLUE, C_BLUE, C_TEAL]
    x2 = np.arange(len(lbls2))
    ax.bar(x2, vals2, width=0.62, color=cols2, edgecolor="#000000", linewidth=0.8)
    for i, v in enumerate(vals2):
        ax.text(i, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x2); ax.set_xticklabels(lbls2, fontsize=7.3, fontweight="bold", rotation=32, ha="right")
    ax.set_ylim(0.0, 0.48)
    ax.set_ylabel("Hierarchical Scaffold OOD R² (higher = better)", fontweight="bold")
    ax.set_title("B. Regime R2: Balanced Scaffold OOD (5-Fold)", fontsize=10.0, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    # Panel C (Bottom-Wide): R4 Activity & Stereoisomer Cliffs on R2 OOD
    ax = fig.add_subplot(gs[1, :])
    cl_lbls = ["E2 RF (Non-Chiral)", "E2 XGB (Chiral 2D)", "E4 Hybrid (Tobit+MMP)", "E5 Meta (NNLS)", "E5 Neural (GatedLM)"]
    all_c = [
        e2["r4_cliffs"]["R2_Hierarchical_OOD_Clamped"]["RF_NonChiral_FP"]["activity_cliffs_ge1"]["dir_acc_pct"],
        e2["r4_cliffs"]["R2_Hierarchical_OOD_Clamped"]["XGB_Chiral_PhysChem"]["activity_cliffs_ge1"]["dir_acc_pct"],
        e4["r4_cliffs"]["R2_Hierarchical_OOD_Clamped"]["Hybrid_ChameleonCyc_GBDT"]["activity_cliffs_ge1"]["dir_acc_pct"],
        a3["r4_cliffs"]["R2_Hierarchical_OOD_Clamped"]["Meta_NNLS"]["activity_cliffs_ge1"]["dir_acc_pct"],
        a2["r4_cliffs"]["R2_Hierarchical_OOD_Clamped"]["Neural_GatedCrossModal"]["activity_cliffs_ge1"]["dir_acc_pct"],
    ]
    st_c = [
        e2["r4_cliffs"]["R2_Hierarchical_OOD_Clamped"]["RF_NonChiral_FP"]["stereoisomer_cliffs_ge1"]["dir_acc_pct"],
        e2["r4_cliffs"]["R2_Hierarchical_OOD_Clamped"]["XGB_Chiral_PhysChem"]["stereoisomer_cliffs_ge1"]["dir_acc_pct"],
        e4["r4_cliffs"]["R2_Hierarchical_OOD_Clamped"]["Hybrid_ChameleonCyc_GBDT"]["stereoisomer_cliffs_ge1"]["dir_acc_pct"],
        a3["r4_cliffs"]["R2_Hierarchical_OOD_Clamped"]["Meta_NNLS"]["stereoisomer_cliffs_ge1"]["dir_acc_pct"],
        a2["r4_cliffs"]["R2_Hierarchical_OOD_Clamped"]["Neural_GatedCrossModal"]["stereoisomer_cliffs_ge1"]["dir_acc_pct"],
    ]
    xc = np.arange(len(cl_lbls))
    w = 0.34
    ax.bar(xc - w/2, all_c, width=w, color=C_BLUE, edgecolor="#000000", linewidth=0.8, label="All Same-Lab Activity Cliffs (|ΔlogP| ≥ 1.0)")
    ax.bar(xc + w/2, st_c, width=w, color=C_GOLD, edgecolor="#000000", linewidth=0.8, label="Exact D/L Stereoisomer Cliffs (|ΔlogP| ≥ 1.0)")
    for i in range(len(xc)):
        ax.text(xc[i] - w/2, all_c[i] + 1.5, f"{all_c[i]:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax.text(xc[i] + w/2, st_c[i] + 1.5, f"{st_c[i]:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(xc); ax.set_xticklabels(cl_lbls, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Directional Accuracy (%)", fontweight="bold")
    ax.set_title("C. Regime R4: R2 Scaffold OOD Activity Cliffs & D/L Stereoisomer Cliffs", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.4, frameon=True, framealpha=1.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    fig.suptitle("Figure 2. Cross-Regime Performance Progression Across Experiments E2–E5 vs. CycPeptMP (2024)", fontsize=11.6, fontweight="bold", y=0.96)
    fig.savefig(OUT_DIR / "Fig2_Benchmark_Progression_v2.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def make_fig3(e3, e4, a3):
    """2-top + 1-bottom layout for Figure 3 (Calibration, NNLS Weights, E3 Negative Control)."""
    fig = plt.figure(figsize=(10.5, 8.4), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 0.95], hspace=0.40, wspace=0.28)

    # Panel A (Top-Left): E4 Conformal Coverage & Tobit AUROC
    ax = fig.add_subplot(gs[0, 0])
    regs = ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]
    rlbls = ["R1\n10-Fold ID", "R2\nScaffold OOD", "R3\nLeave-Src OOD"]
    cov = [100 * e4["calibration_and_conformal"][r]["empirical_coverage_at_val_cal_qhat"] for r in regs]
    auc = [100 * e4["calibration_and_conformal"][r]["censored_le_neg8_auroc"] for r in regs]
    x = np.arange(3); w = 0.34
    ax.bar(x - w/2, cov, width=w, color=C_BLUE, edgecolor="#000000", linewidth=0.8, label="Conformal 90% Coverage (%)")
    ax.bar(x + w/2, auc, width=w, color=C_TEAL, edgecolor="#000000", linewidth=0.8, label="Tobit Censored (≤ −8) AUROC (%)")
    ax.axhline(90.0, color=C_ORANGE, linestyle="--", linewidth=1.3, label="Target Coverage (90%)")
    for i in range(3):
        ax.text(x[i] - w/2, cov[i] + 1.5, f"{cov[i]:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax.text(x[i] + w/2, auc[i] + 1.5, f"{auc[i]:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(rlbls, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 120)
    ax.set_ylabel("Percentage (%)", fontweight="bold")
    ax.set_title("A. E4 Conformal Coverage & Tobit AUROC", fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=1.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    # Panel B (Top-Right): E5 Meta_NNLS Adaptive Weight Shift
    ax = fig.add_subplot(gs[0, 1])
    w_e2, w_e4, w_clm, w_plm = [58.4, 73.8, 67.3], [37.2, 16.9, 9.8], [1.7, 0.0, 22.9], [2.7, 9.3, 0.0]
    ax.bar(x, w_e2, width=0.52, color=C_BLUE, edgecolor="#000000", linewidth=0.8, label="E2 Chiral Trees")
    ax.bar(x, w_e4, width=0.52, bottom=w_e2, color=C_GOLD, edgecolor="#000000", linewidth=0.8, label="E4 Ring Net")
    b2 = np.array(w_e2) + np.array(w_e4)
    ax.bar(x, w_clm, width=0.52, bottom=b2, color=C_ORANGE, edgecolor="#000000", linewidth=0.8, label="E5 Chemical LM")
    b3 = b2 + np.array(w_clm)
    ax.bar(x, w_plm, width=0.52, bottom=b3, color=C_TEAL, edgecolor="#000000", linewidth=0.8, label="E5 ESM-2 PLM")
    for i in range(3):
        ax.text(x[i], w_e2[i]/2, f"{w_e2[i]:.1f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#FFFFFF")
        if w_e4[i] >= 8:
            ax.text(x[i], w_e2[i] + w_e4[i]/2, f"{w_e4[i]:.1f}%", ha="center", va="center", fontsize=8.3, fontweight="bold")
        if w_clm[i] >= 8:
            ax.text(x[i], b2[i] + w_clm[i]/2, f"{w_clm[i]:.1f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#FFFFFF")
        if w_plm[i] >= 8:
            ax.text(x[i], b3[i] + w_plm[i]/2, f"{w_plm[i]:.1f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#FFFFFF")
    ax.set_xticks(x); ax.set_xticklabels(rlbls, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 122)
    ax.set_ylabel("Normalized Convex Meta-Weight (%)", fontweight="bold")
    ax.set_title("B. E5 Meta_NNLS Adaptive Weight Shift", fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True, framealpha=1.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    # Panel C (Bottom-Wide): E3 Local-MMFF 3D Negative Control
    ax = fig.add_subplot(gs[1, :])
    e3_lbls = ["R1 10-Fold\n(XGB)", "R1 10-Fold\n(LGBM)", "R2 Scaffold OOD\n(XGB)", "R2 Scaffold OOD\n(LGBM)", "R3 Leave-Src OOD\n(XGB)"]
    b_keys = [
        ("R1_10Fold_CV_Clamped", "XGB"),
        ("R1_10Fold_CV_Clamped", "LGBM"),
        ("R2_Hierarchical_OOD_Clamped", "XGB"),
        ("R2_Hierarchical_OOD_Clamped", "LGBM"),
        ("R3_Leave_Source_Out_Clamped", "XGB"),
    ]
    means, errs = [], []
    for rk, ck in b_keys:
        bdict = e3["bootstrap_E3_vs_E2"][rk]
        match_k = [k for k in bdict.keys() if ck in k][0]
        d = bdict[match_k]["delta_R2"]
        means.append(d["mean"])
        errs.append((d["ci95"][1] - d["ci95"][0]) / 2.0)
    xe = np.arange(len(e3_lbls))
    ax.bar(xe, means, yerr=errs, capsize=4, width=0.52, color=C_ORANGE, edgecolor="#000000", linewidth=0.85, error_kw=dict(ecolor="#000000", lw=1.2))
    ax.axhline(0.0, color="#000000", linewidth=1.1)
    for i, (m, e) in enumerate(zip(means, errs)):
        ax.text(i, m - e - 0.004, f"{m:.3f}", ha="center", va="top", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xe); ax.set_xticklabels(e3_lbls, fontsize=8.6, fontweight="bold")
    ax.set_ylim(-0.105, 0.015)
    ax.set_ylabel("Paired ΔR² (E3 RDKit-3D minus E2 2D)", fontweight="bold")
    ax.set_title("C. Experiment E3 Local-MMFF94s 3D Negative Control (⟨ΔRg⟩ = 0.007 Å; All p < 0.0005)", fontsize=10.2, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    fig.suptitle("Figure 3. Uncertainty Calibration, Adaptive Meta-Stacking Under Shift, and E3 Local-3D Negative Control", fontsize=11.4, fontweight="bold", y=0.96)
    fig.savefig(OUT_DIR / "Fig3_Calibration_and_E3_v2.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def make_fig4(a4):
    """2-top + 1-bottom layout for Figure 4 (Linear Probing, SAE Latents, SAE Controls)."""
    fig = plt.figure(figsize=(11.6, 8.8), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 0.95], hspace=0.42, wspace=0.72)

    # Panel A (Top-Left): Concept probing heatmap
    ax = fig.add_subplot(gs[0, 0])
    models = ["ChemBERTa-77M-MTR", "ChemBERTa-77M-MLM", "ESM-2-35M", "Concat_All3_LMs"]
    mlbls = ["ChemBERTa\nMTR", "ChemBERTa\nMLM", "ESM-2\n35M", "All 3\nConcat"]
    levs = ["MW", "HBD", "TPSA", "MolLogP", "N_methyl_amide_ratio", "D/L_stereochemical_balance", "MaxRingSize"]
    llbls = ["MW", "HBD", "TPSA", "LogP", "N-Me", "D/L Bal.", "MaxRing"]
    mat = np.array([[a4["part_a_linear_probing"][m][lv]["R2"] for lv in levs] for m in models])
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.25, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_label("Probe R²", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(len(llbls))); ax.set_xticklabels(llbls, rotation=32, ha="right", fontsize=8.0, fontweight="bold")
    ax.set_yticks(np.arange(len(mlbls))); ax.set_yticklabels(mlbls, fontsize=8.2, fontweight="bold")
    for i in range(len(models)):
        for j in range(len(levs)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF" if v > 0.65 else "#000000")
    ax.set_title("A. Foundation Model Concept Probing", fontsize=10.0, fontweight="bold", pad=8)

    # Panel B (Top-Right): Top-8 Monosemantic SAE Latents
    ax = fig.add_subplot(gs[0, 1])
    top8 = a4["part_b_sae_discovery"]["top12_latents"][:8][::-1]
    short_c = {"HallKierAlpha": "HallKierAlpha", "N_Me_count": "N-Me Count", "N_methyl_amide_ratio": "N-Me Ratio", "Amide_NH_count": "Amide NH", "BertzCT": "BertzCT"}
    ylbls = [f"#{r['latent_id']} ({short_c.get(r['top_concept_all26'], r['top_concept_all26'])})" for r in top8]
    deltas = [r["delta_logP_active_minus_inactive"] for r in top8]
    cols = [C_TEAL if d > 0 else C_ORANGE for d in deltas]
    y = np.arange(len(top8))
    ax.barh(y, deltas, height=0.66, color=cols, edgecolor="#000000", linewidth=0.7)
    ax.axvline(0.0, color="#000000", linewidth=1.0)
    for i, d in enumerate(deltas):
        if d > 0:
            ax.text(d + 0.03, i, f"{d:+.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold")
        else:
            ax.text(d - 0.03, i, f"{d:+.2f}", va="center", ha="right", fontsize=8.0, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(ylbls, fontsize=7.8, fontweight="bold")
    ax.set_xlim(-0.88, 1.20)
    ax.set_xlabel("ΔlogP (Active − Inactive Peptides)", fontweight="bold")
    ax.set_title("B. Top-K SAE Monosemantic Latents (R² = 0.994)", fontsize=10.0, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.35, color="#000000")

    # Panel C (Bottom-Wide): Inside-Fold SAE-32 vs Zero-SAE & Matched Random Controls
    ax = fig.add_subplot(gs[1, :])
    regs = ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]
    rlbls = ["R1: 10-Fold Random CV (ID)", "R2: Balanced Scaffold OOD", "R3: Leave-Source-Out OOD"]
    bc = a4["part_c_leakfree_benchmark"]["bootstrap_comparisons"]
    v_pca = [bc[r]["SAE32_vs_RawPCA32_ZeroSAE"]["delta_R2"]["mean"] for r in regs]
    v_rnd = [bc[r]["SAE32_vs_RandProj32_Matched"]["delta_R2"]["mean"] for r in regs]
    v_e2 = [bc[r]["SAE32_vs_E2"]["delta_R2"]["mean"] for r in regs]
    x = np.arange(3); w = 0.25
    ax.bar(x - w, v_pca, width=w, color=C_TEAL, edgecolor="#000000", linewidth=0.8, label="SAE-32 vs. Zero-SAE (RawPCA-32)")
    ax.bar(x, v_rnd, width=w, color=C_BLUE, edgecolor="#000000", linewidth=0.8, label="SAE-32 vs. Matched Random (RandProj-32)")
    ax.bar(x + w, v_e2, width=w, color=C_GOLD, edgecolor="#000000", linewidth=0.8, label="SAE-32 vs. E2 LGBM Baseline")
    ax.axhline(0.0, color="#000000", linewidth=1.0)
    for i in range(3):
        ax.text(x[i] - w, v_pca[i] + 0.0025, f"{v_pca[i]:+.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax.text(x[i], v_rnd[i] + 0.0025, f"{v_rnd[i]:+.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        if v_e2[i] >= 0:
            ax.text(x[i] + w, v_e2[i] + 0.0025, f"{v_e2[i]:+.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        else:
            ax.text(x[i] + w, v_e2[i] - 0.003, f"{v_e2[i]:+.3f}", ha="center", va="top", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(rlbls, fontsize=8.8, fontweight="bold")
    ax.set_ylim(-0.015, 0.095)
    ax.set_ylabel("Paired ΔR² (higher = SAE-32 wins)", fontweight="bold")
    ax.set_title("C. Leak-Free Inside-Fold Top-K SAE-32 vs. Zero-SAE & Matched Random Controls (All p ≤ 0.002)", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=1.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    fig.suptitle("Figure 4. Mechanistic Interpretability: LM Concept Blind Spots & Top-K SAE Sparse Feature Injection", fontsize=11.4, fontweight="bold", y=0.96)
    fig.savefig(OUT_DIR / "Fig4_SAE_Interpretability_v2.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def make_fig5_scaling(e5b):
    """Vertical 2x1 stacked layout for Figure 5 (ESM-2 Scaling Audit) so every number is huge & clear."""
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 8.2), dpi=300)
    fig.subplots_adjust(left=0.14, right=0.95, top=0.90, bottom=0.09, hspace=0.42)

    models = list(e5b["part_a_linear_probing"].keys())
    levers = ["MW", "HBD", "TPSA", "MolLogP", "N_methyl_amide_ratio", "D/L_stereochemical_balance", "MaxRingSize"]
    short_lv = ["MW", "HBD", "TPSA", "MolLogP", "N-Me Ratio", "D/L Balance", "MaxRingSize"]

    ax = axes[0]
    mat = np.array([[e5b["part_a_linear_probing"][m][lv]["R2"] for lv in levers] for m in models])
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.20, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("5-Fold Linear Probe R²", fontsize=8.8, fontweight="bold")
    ax.set_xticks(np.arange(len(short_lv))); ax.set_xticklabels(short_lv, fontsize=8.8, fontweight="bold")
    ax.set_yticks(np.arange(len(models))); ax.set_yticklabels(["ESM-2 35M", "ESM-2 150M", "ESM-2 650M"], fontsize=9.0, fontweight="bold")
    for i in range(len(models)):
        for j in range(len(levers)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF" if v > 0.65 else "#000000")
    ax.set_title("A. Scaling ESM-2 by 18.5× (35M → 650M) Does Not Fix D/L Chirality or N-Methylation Blind Spots", fontsize=10.0, fontweight="bold", pad=8)

    ax = axes[1]
    e2_r2 = e5b["e2_baseline_r2_ood"]["R2"]
    blbls = ["E2 Chiral 2D\n(No PLM)", "ESM-2 35M\n(480-d, Winner)", "ESM-2 150M\n(640-d)", "ESM-2 650M\n(1,280-d)"]
    bvals = [e2_r2] + [e5b["part_b_early_fusion"]["R2_Hierarchical_OOD_Clamped"][m]["all"]["R2"] for m in models]
    x = np.arange(len(blbls))
    ax.bar(x, bvals, width=0.52, color=[C_BLUE, C_TEAL, C_GOLD, C_ORANGE], edgecolor="#000000", linewidth=0.9)
    ax.axhline(e2_r2, color="#000000", linestyle="--", linewidth=1.2)
    for i, v in enumerate(bvals):
        ax.text(i, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(blbls, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0.34, 0.45)
    ax.set_ylabel("R2 Balanced Scaffold OOD R²", fontweight="bold")
    ax.set_title("B. Inverse Scaling on R2 Scaffold OOD: Compact ESM-2 35M Outperforms 150M and 650M", fontsize=10.0, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#000000")

    fig.suptitle("Figure 5. ESM-2 Scaling Audit (35M → 150M → 650M): Chirality Blind Spot & Inverse OOD Scaling", fontsize=11.4, fontweight="bold", y=0.96)
    fig.savefig(OUT_DIR / "Fig5_ESM2_Scaling_v2.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main():
    df, df_conf, e1, e2, e3, e4, a1, a2, a3, a4, e5b = load_all()
    make_fig1(df, df_conf, e1)
    make_fig2(e2, e3, e4, a1, a2, a3, a4)
    make_fig3(e3, e4, a3)
    make_fig4(a4)
    make_fig5_scaling(e5b)
    print(f"ALL 5 ENLARGED 2+1 / VERTICAL V2 FIGURES SAVED TO: {OUT_DIR}")


if __name__ == "__main__":
    main()
