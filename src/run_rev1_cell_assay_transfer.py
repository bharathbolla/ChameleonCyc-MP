#!/usr/bin/env python3
"""
Reviewer 1 Specialist Experiment — Cross-Assay Cell-Based Permeability Transfer
(Caco-2, RRCK, and MDCK subsets of CycPeptMPDB).

Directly addresses Reviewer 1's #1 computational critique:
"Lack of Cell-Based & Active Efflux Assays: evaluate whether chiral descriptors
or foundation models transfer to Caco-2, MDCK, and RRCK subsets in CycPeptMPDB."

Strict AGENTS.md rigor invariants:
- Relative Path(__file__) resolution (zero hardcoded machine paths).
- Canonical RDKit stereochemistry-preserving SMILES & connectivity audit.
- Programmatic unit-tested acyclic N-methyl amide SMARTS (rejects Proline).
- Zero data leakage:
  * PAMPA-Transfer predictor trained strictly on PAMPA peptides with ZERO
    canonical_smiles AND ZERO connectivity_smiles overlap with the target cell assay.
  * Inside-fold StandardScaler, inside-fold PCA, and inside-fold Top-K SAE
    with fresh model/optimizer instantiation per fold.
- Dual reporting of primary clamped [-8, -4] targets, unclamped raw targets,
  and conflict-excluded sensitivity subset.
- 2,000-replicate quartile-stratified paired bootstrap 95% CIs and two-sided p-values.
- Direct peak CUDA VRAM measurement via torch.cuda.max_memory_allocated().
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
from rdkit import Chem, DataStructs, RDLogger
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from e2_refine_r2_and_baselines import (  # noqa: E402
    compute_features,
    compute_metrics,
    paired_bootstrap_delta,
)
from e5_agent4_sae_mech_interp import (  # noqa: E402
    encode_sae,
    set_all_seeds,
    train_topk_sae,
)
from e5_dual_lm_clm_plm import (  # noqa: E402
    extract_hf_embeddings,
    helm_to_aa_sequence,
)

SEED = 42
N_BOOT = 2000
N_FOLDS = 5

PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results" / "rev_experiments"
LOG_DIR = ROOT / "logs"
for d in (OUT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("Rev1_Cell_Assay_Transfer")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(LOG_DIR / "rev1_cell_assay_transfer.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def canonicalize_smiles_series(series: pd.Series) -> tuple[list[str], list[str]]:
    can_iso, can_flat = [], []
    for s in series:
        s_clean = " ".join(str(s).strip().split())
        mol = Chem.MolFromSmiles(s_clean)
        assert mol is not None, f"Failed to parse SMILES: {s_clean}"
        can_iso.append(Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))
        can_flat.append(Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True))
    return can_iso, can_flat


def audit_assay_subset(
    ma_df: pd.DataFrame,
    pampa_df: pd.DataFrame,
    assay_name: str,
    col_name: str,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict]:
    """Audit raw rows, duplicates, conflicts, stereoisomer density, and PAMPA overlap."""
    sub = ma_df[ma_df[col_name].notna()].copy()
    sub = sub.sort_values("CycPeptMPDB_ID").reset_index(drop=True)
    can_iso, can_flat = canonicalize_smiles_series(sub["canonical_smiles"])
    sub["canonical_smiles"] = can_iso
    sub["connectivity_smiles"] = can_flat

    n_raw = len(sub)
    n_unique_can = int(sub["canonical_smiles"].nunique())
    n_unique_conn = int(sub["connectivity_smiles"].nunique())

    dup_mask = sub.duplicated("canonical_smiles", keep=False)
    n_dup_rows = int(dup_mask.sum())

    grp = sub.groupby("canonical_smiles")[col_name]
    rng_per_smi = grp.max() - grp.min()
    conflict_smis_any = set(rng_per_smi[rng_per_smi > 1e-6].index)
    conflict_smis_gt05 = set(rng_per_smi[rng_per_smi > 0.5].index)

    # Canonical benchmark denominator: keep='first' (sorted by CycPeptMPDB_ID)
    dedup = sub.drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
    dedup["is_conflict_any"] = dedup["canonical_smiles"].isin(conflict_smis_any)
    dedup["is_conflict_gt05"] = dedup["canonical_smiles"].isin(conflict_smis_gt05)

    # Stereoisomer density among unique canonical peptides
    conn_counts = dedup["connectivity_smiles"].value_counts()
    stereo_conns = set(conn_counts[conn_counts > 1].index)
    n_stereo_peptides = int(dedup["connectivity_smiles"].isin(stereo_conns).sum())
    n_stereo_families = int(len(stereo_conns))
    stereo_pct = round(100.0 * n_stereo_peptides / max(len(dedup), 1), 2)

    # Overlap with canonical PAMPA
    pampa_can_set = set(pampa_df["canonical_smiles"])
    pampa_conn_set = set(pampa_df["connectivity_smiles"])
    ov_can = int(dedup["canonical_smiles"].isin(pampa_can_set).sum())
    ov_conn = int(dedup["connectivity_smiles"].isin(pampa_conn_set).sum())

    # PAMPA-vs-Cell correlation on exact overlapping canonical compounds
    merged = dedup[["canonical_smiles", col_name]].merge(
        pampa_df[["canonical_smiles", "logp_pampa"]],
        on="canonical_smiles",
        how="inner",
    )
    y_cell = merged[col_name].to_numpy(dtype=np.float64)
    y_pampa = merged["logp_pampa"].to_numpy(dtype=np.float64)
    y_cell_cl = np.clip(y_cell, -8.0, -4.0)
    y_pampa_cl = np.clip(y_pampa, -8.0, -4.0)
    mask_no10 = (y_cell > -9.9) & (y_pampa > -9.9)

    def corr_block(a, b):
        if len(a) < 3:
            return {"n": int(len(a))}
        r, p_r = pearsonr(a, b)
        rho, p_rho = spearmanr(a, b)
        mae = float(np.mean(np.abs(a - b)))
        rmse = float(np.sqrt(np.mean((a - b) ** 2)))
        return {
            "n": int(len(a)),
            "pearson_r": round(float(r), 4),
            "pearson_p": float(f"{p_r:.3e}"),
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(f"{p_rho:.3e}"),
            "direct_MAE": round(mae, 4),
            "direct_RMSE": round(rmse, 4),
        }

    vals = dedup[col_name].to_numpy(dtype=np.float64)
    audit = {
        "assay": assay_name,
        "column": col_name,
        "n_raw_rows": n_raw,
        "n_unique_canonical": n_unique_can,
        "n_unique_connectivity": n_unique_conn,
        "n_duplicate_rows": n_dup_rows,
        "n_conflict_canonical_any": len(conflict_smis_any),
        "n_conflict_canonical_gt05": len(conflict_smis_gt05),
        "stereoisomer_peptides_n": n_stereo_peptides,
        "stereoisomer_families_n": n_stereo_families,
        "stereoisomer_density_pct": stereo_pct,
        "pampa_overlap_canonical_n": ov_can,
        "pampa_overlap_canonical_pct": round(100.0 * ov_can / max(n_unique_can, 1), 2),
        "pampa_overlap_connectivity_n": ov_conn,
        "pampa_overlap_connectivity_pct": round(100.0 * ov_conn / max(n_unique_can, 1), 2),
        "target_stats": {
            "min": round(float(vals.min()), 4),
            "max": round(float(vals.max()), 4),
            "mean": round(float(vals.mean()), 4),
            "median": round(float(np.median(vals)), 4),
            "std": round(float(vals.std()), 4),
            "n_le_neg8": int(np.sum(vals <= -8.0)),
            "n_eq_neg10": int(np.sum(vals == -10.0)),
        },
        "pampa_vs_cell_overlap": {
            "clamped_neg8_neg4": corr_block(y_pampa_cl, y_cell_cl),
            "raw_unclamped": corr_block(y_pampa, y_cell),
            "excluding_neg10_sentinel": corr_block(y_pampa[mask_no10], y_cell[mask_no10]),
        },
    }
    logger.info(
        "[AUDIT %s] N=%d unique (raw=%d) | stereo=%d (%.1f%%) | PAMPA overlap=%d (%.1f%%) | "
        "PAMPA-vs-Cell clamped r=%.3f, rho=%.3f",
        assay_name,
        n_unique_can,
        n_raw,
        n_stereo_peptides,
        stereo_pct,
        ov_can,
        audit["pampa_overlap_canonical_pct"],
        audit["pampa_vs_cell_overlap"]["clamped_neg8_neg4"]["pearson_r"],
        audit["pampa_vs_cell_overlap"]["clamped_neg8_neg4"]["spearman_rho"],
    )
    return dedup, audit


def build_scaffold_ood_folds(fps_chiral: list, n_folds: int = N_FOLDS, logger=None):
    """Balanced Hierarchical Average-Linkage Scaffold OOD 5-fold split on chiral Morgan-2 Tanimoto."""
    n = len(fps_chiral)
    dists_condensed = np.empty(n * (n - 1) // 2, dtype=np.float32)
    k = 0
    for i in range(n - 1):
        sims = DataStructs.BulkTanimotoSimilarity(fps_chiral[i], fps_chiral[i + 1 :])
        m = len(sims)
        dists_condensed[k : k + m] = 1.0 - np.asarray(sims, dtype=np.float32)
        k += m

    Z = linkage(dists_condensed, method="average")
    best_labels, best_t = None, None
    for t in [0.60, 0.55, 0.50, 0.45, 0.42, 0.40, 0.35]:
        labels = fcluster(Z, t=t, criterion="distance")
        _, counts = np.unique(labels, return_counts=True)
        max_frac = counts.max() / n
        if max_frac <= 0.22 and len(counts) >= n_folds * 2:
            best_labels = labels
            best_t = t
            break
    if best_labels is None:
        best_labels = fcluster(Z, t=max(n_folds * 4, 20), criterion="maxclust")
        best_t = -max(n_folds * 4, 20)

    cl_map = {}
    for idx, cid in enumerate(best_labels):
        cl_map.setdefault(int(cid), []).append(idx)
    clusters = sorted([sorted(v) for v in cl_map.values()], key=lambda c: (-len(c), c[0]))

    fold_lists = [[] for _ in range(n_folds)]
    for cl in clusters:
        target = int(np.argmin([len(fl) for fl in fold_lists]))
        fold_lists[target].extend(cl)

    fold_ids = np.full(n, -1, dtype=int)
    for f_idx, members in enumerate(fold_lists):
        for m in members:
            fold_ids[m] = f_idx
    assert np.all(fold_ids >= 0)

    # Audit nearest-neighbor Tanimoto similarity between each test fold and its train folds
    nn_sims = []
    for f_idx in range(n_folds):
        te = np.where(fold_ids == f_idx)[0]
        tr = np.where(fold_ids != f_idx)[0]
        tr_fps = [fps_chiral[i] for i in tr]
        for ti in te:
            nn_sims.append(float(max(DataStructs.BulkTanimotoSimilarity(fps_chiral[ti], tr_fps))))
    nn_arr = np.array(nn_sims)
    stats = {
        "method": "hierarchical_average_linkage_chiral_morgan2",
        "distance_threshold": best_t,
        "n_clusters": len(clusters),
        "largest_cluster_size": len(clusters[0]),
        "fold_sizes": [int(len(fl)) for fl in fold_lists],
        "nn_tanimoto_mean": round(float(nn_arr.mean()), 4),
        "nn_tanimoto_median": round(float(np.median(nn_arr)), 4),
        "nn_tanimoto_p90": round(float(np.percentile(nn_arr, 90)), 4),
        "nn_tanimoto_max": round(float(nn_arr.max()), 4),
        "frac_test_le_050": round(float(np.mean(nn_arr <= 0.50)), 4),
        "frac_test_le_060": round(float(np.mean(nn_arr <= 0.60)), 4),
    }
    if logger:
        logger.info(
            "Scaffold OOD (N=%d): %d clusters, folds=%s, median NN-Tanimoto=%.3f (p90=%.3f)",
            n,
            stats["n_clusters"],
            stats["fold_sizes"],
            stats["nn_tanimoto_median"],
            stats["nn_tanimoto_p90"],
        )
    return fold_ids, stats


def build_stratified_folds(y: np.ndarray, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    bins = np.digitize(y, np.quantile(y, [0.25, 0.50, 0.75]))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_ids = np.full(len(y), -1, dtype=int)
    for f_idx, (_, te_idx) in enumerate(skf.split(np.zeros(len(y)), bins)):
        fold_ids[te_idx] = f_idx
    assert np.all(fold_ids >= 0)
    return fold_ids


def get_full_lm_embeddings(
    target_dfs: dict[str, pd.DataFrame],
    pampa_df: pd.DataFrame,
    device: torch.device,
    logger: logging.Logger,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], float]:
    """
    Build full-coverage frozen embeddings (1248-d = ChemBERTa-MTR + ChemBERTa-MLM + ESM2-35M,
    plus standalone 480-d ESM2-35M) for every unique peptide across Caco-2, RRCK, and MDCK.
    Reuses cached e5_pretrained_lm_embeddings.npz for overlapping PAMPA peptides and extracts
    non-overlapping peptides on GPU using the exact same three pretrained models.
    """
    emb_npz = np.load(PROC_DIR / "e5_pretrained_lm_embeddings.npz", allow_pickle=True)
    pampa_cb = emb_npz["chemberta"]
    pampa_mlm = emb_npz["pepclm"]
    pampa_esm = emb_npz["esm2"]
    assert pampa_cb.shape[0] == len(pampa_df)

    smi_to_pampa_idx = {s: i for i, s in enumerate(pampa_df["canonical_smiles"].tolist())}

    # Collect unique non-overlapping SMILES + HELM across all target cell assays
    missing_smis = []
    missing_helm = {}
    for df in target_dfs.values():
        for smi, helm in zip(df["canonical_smiles"].tolist(), df["HELM_clean"].astype(str).tolist()):
            if smi not in smi_to_pampa_idx and smi not in missing_helm:
                missing_smis.append(smi)
                missing_helm[smi] = helm

    missing_smis = sorted(missing_smis)
    logger.info(
        "LM Embeddings: %d unique non-PAMPA cell-assay peptides require GPU extraction (rest cached).",
        len(missing_smis),
    )

    extra_cb, extra_mlm, extra_esm = None, None, None
    peak_vram_mb = 0.0
    if missing_smis:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        aa_seqs = [helm_to_aa_sequence(missing_helm[s]) for s in missing_smis]
        extra_cb = extract_hf_embeddings("DeepChem/ChemBERTa-77M-MTR", missing_smis, device, logger, max_len=256, batch_size=64)
        extra_mlm = extract_hf_embeddings("DeepChem/ChemBERTa-77M-MLM", missing_smis, device, logger, max_len=256, batch_size=64)
        extra_esm = extract_hf_embeddings("facebook/esm2_t12_35M_UR50D", aa_seqs, device, logger, max_len=64, batch_size=128)
        if device.type == "cuda":
            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)

    missing_to_idx = {s: i for i, s in enumerate(missing_smis)}

    out = {}
    for assay_name, df in target_dfs.items():
        n = len(df)
        X_cb = np.zeros((n, pampa_cb.shape[1]), dtype=np.float32)
        X_mlm = np.zeros((n, pampa_mlm.shape[1]), dtype=np.float32)
        X_esm = np.zeros((n, pampa_esm.shape[1]), dtype=np.float32)
        for i, smi in enumerate(df["canonical_smiles"].tolist()):
            if smi in smi_to_pampa_idx:
                j = smi_to_pampa_idx[smi]
                X_cb[i] = pampa_cb[j]
                X_mlm[i] = pampa_mlm[j]
                X_esm[i] = pampa_esm[j]
            else:
                j = missing_to_idx[smi]
                X_cb[i] = extra_cb[j]
                X_mlm[i] = extra_mlm[j]
                X_esm[i] = extra_esm[j]
        X_lm_all = np.hstack([X_cb, X_mlm, X_esm]).astype(np.float32)
        out[assay_name] = (X_lm_all, X_esm.astype(np.float32))
    return out, peak_vram_mb


def fit_pampa_transfer_predictor(
    pampa_df: pd.DataFrame,
    X_pampa_fp_chiral: np.ndarray,
    X_pampa_desc: np.ndarray,
    target_df: pd.DataFrame,
    X_target_fp_chiral: np.ndarray,
    X_target_desc: np.ndarray,
    logger: logging.Logger,
) -> tuple[np.ndarray, dict]:
    """
    Train a Chiral 2D LightGBM predictor strictly on PAMPA peptides that have
    ZERO canonical_smiles overlap AND ZERO connectivity_smiles overlap with
    the entire target cell assay. Predicts out-of-domain PAMPA permeability
    for every peptide in target_df with guaranteed zero data leakage.
    """
    target_can = set(target_df["canonical_smiles"])
    target_conn = set(target_df["connectivity_smiles"])

    keep_mask = ~(
        pampa_df["canonical_smiles"].isin(target_can)
        | pampa_df["connectivity_smiles"].isin(target_conn)
    ).to_numpy()

    # Runtime zero-leakage assertion
    kept_can = set(pampa_df.loc[keep_mask, "canonical_smiles"])
    kept_conn = set(pampa_df.loc[keep_mask, "connectivity_smiles"])
    assert len(kept_can & target_can) == 0, "LEAKAGE: canonical SMILES overlap in PAMPA transfer!"
    assert len(kept_conn & target_conn) == 0, "LEAKAGE: connectivity SMILES overlap in PAMPA transfer!"

    y_pampa_tr = np.clip(pampa_df.loc[keep_mask, "logp_pampa"].to_numpy(dtype=np.float64), -8.0, -4.0)
    scaler = StandardScaler()
    X_tr = np.hstack([X_pampa_fp_chiral[keep_mask], scaler.fit_transform(X_pampa_desc[keep_mask])])
    X_te = np.hstack([X_target_fp_chiral, scaler.transform(X_target_desc)])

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
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_tr, y_pampa_tr)
    pampa_preds = model.predict(X_te).astype(np.float64)

    info = {
        "n_pampa_total": int(len(pampa_df)),
        "n_pampa_excluded_overlap": int((~keep_mask).sum()),
        "n_pampa_train_strict_nonoverlap": int(keep_mask.sum()),
        "canonical_overlap_asserted_zero": True,
        "connectivity_overlap_asserted_zero": True,
    }
    logger.info(
        "PAMPA-Transfer predictor trained strictly on N=%d non-overlapping PAMPA peptides (excluded %d).",
        info["n_pampa_train_strict_nonoverlap"],
        info["n_pampa_excluded_overlap"],
    )
    return pampa_preds, info


def make_lgbm(n_train: int, seed: int) -> lgb.LGBMRegressor:
    """Fresh, well-regularized LightGBM regressor adapted cleanly to dataset size."""
    small = n_train < 250
    return lgb.LGBMRegressor(
        n_estimators=400 if small else 500,
        num_leaves=15 if small else 31,
        learning_rate=0.04,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_alpha=0.2,
        reg_lambda=1.5,
        min_child_samples=8 if small else 15,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def run_cv_benchmark(
    assay_name: str,
    split_name: str,
    fold_ids: np.ndarray,
    y_clamped: np.ndarray,
    y_raw: np.ndarray,
    conflict_mask: np.ndarray,
    X_fp_nc: np.ndarray,
    X_fp_c: np.ndarray,
    X_desc: np.ndarray,
    X_lm_all: np.ndarray,
    X_esm2: np.ndarray,
    pampa_pred: np.ndarray,
    device: torch.device,
    logger: logging.Logger,
) -> dict:
    """Run all 6 models strictly inside-fold and compute metrics + 2,000-rep paired bootstrap."""
    n = len(y_clamped)
    model_names = [
        "NonChiral_2D_RF",
        "Chiral_2D_LGBM",
        "Chiral_2D_LGBM_plus_PAMPA_Transfer",
        "Chiral_2D_LGBM_plus_TopK_SAE",
        "Chiral_2D_LGBM_plus_ESM2_PCA16",
        "Chiral_2D_LGBM_plus_PAMPA_and_SAE",
        "ZeroShot_PAMPA_LGBM",
    ]
    oof_preds = {m: np.zeros(n, dtype=np.float64) for m in model_names}
    oof_preds["ZeroShot_PAMPA_LGBM"] = pampa_pred.copy()
    sae_recon_r2s = []

    for f_idx in range(N_FOLDS):
        te = np.where(fold_ids == f_idx)[0]
        tr = np.where(fold_ids != f_idx)[0]
        f_seed = SEED + f_idx * 101

        y_tr = y_clamped[tr]

        # 1. Non-Chiral 2D RF (2048-bit Non-Chiral Morgan FP only, matching E2 baseline)
        rf = RandomForestRegressor(
            n_estimators=300, max_features=0.33, min_samples_leaf=2, n_jobs=-1, random_state=f_seed
        )
        rf.fit(X_fp_nc[tr], y_tr)
        oof_preds["NonChiral_2D_RF"][te] = rf.predict(X_fp_nc[te])

        # Inside-fold standardization for 26 RDKit descriptors
        sc_desc = StandardScaler()
        Xd_tr = sc_desc.fit_transform(X_desc[tr])
        Xd_te = sc_desc.transform(X_desc[te])

        X_chiral_tr = np.hstack([X_fp_c[tr], Xd_tr])
        X_chiral_te = np.hstack([X_fp_c[te], Xd_te])

        # 2. Chiral 2D LightGBM (2048-bit Chiral Morgan FP + 26 RDKit descriptors)
        m_c2d = make_lgbm(len(tr), f_seed)
        m_c2d.fit(X_chiral_tr, y_tr)
        oof_preds["Chiral_2D_LGBM"][te] = m_c2d.predict(X_chiral_te)

        # 3. Chiral 2D LightGBM + PAMPA-Transfer feature (strictly non-overlapping PAMPA model)
        sc_pt = StandardScaler()
        pt_tr = sc_pt.fit_transform(pampa_pred[tr].reshape(-1, 1))
        pt_te = sc_pt.transform(pampa_pred[te].reshape(-1, 1))
        m_pt = make_lgbm(len(tr), f_seed)
        m_pt.fit(np.hstack([X_chiral_tr, pt_tr]), y_tr)
        oof_preds["Chiral_2D_LGBM_plus_PAMPA_Transfer"][te] = m_pt.predict(np.hstack([X_chiral_te, pt_te]))

        # 4. Chiral 2D LightGBM + Inside-Fold Top-K SAE (trained strictly on X_lm_all[tr])
        sc_lm = StandardScaler()
        Xlm_tr = sc_lm.fit_transform(X_lm_all[tr])
        Xlm_te = sc_lm.transform(X_lm_all[te])
        sae_model, sae_stats = train_topk_sae(
            Xlm_tr,
            d_sae=512,
            k=32,
            epochs=50,
            batch_size=min(128, len(tr)),
            lr=1e-3,
            aux_k=32,
            seed=f_seed,
            device=device,
        )
        sae_recon_r2s.append(sae_stats["recon_r2"])
        Z_tr = encode_sae(sae_model, Xlm_tr, device=device)
        Z_te = encode_sae(sae_model, Xlm_te, device=device)
        # Rank Top-32 SAE latents strictly on training fold y_tr
        corrs = np.array([
            abs(np.corrcoef(Z_tr[:, j], y_tr)[0, 1]) if Z_tr[:, j].std() > 1e-8 else 0.0
            for j in range(Z_tr.shape[1])
        ])
        top32 = np.argsort(corrs)[::-1][:32]
        sc_sae = StandardScaler()
        Zs_tr = sc_sae.fit_transform(Z_tr[:, top32])
        Zs_te = sc_sae.transform(Z_te[:, top32])

        m_sae = make_lgbm(len(tr), f_seed)
        m_sae.fit(np.hstack([X_chiral_tr, Zs_tr]), y_tr)
        oof_preds["Chiral_2D_LGBM_plus_TopK_SAE"][te] = m_sae.predict(np.hstack([X_chiral_te, Zs_te]))

        # 5. Chiral 2D LightGBM + Frozen ESM-2 35M PCA-16 (zero-SAE PLM control, inside-fold)
        sc_esm = StandardScaler()
        Xe_tr = sc_esm.fit_transform(X_esm2[tr])
        Xe_te = sc_esm.transform(X_esm2[te])
        n_comp = min(16, len(tr) - 1, Xe_tr.shape[1])
        pca = PCA(n_components=n_comp, random_state=f_seed)
        Ep_tr = pca.fit_transform(Xe_tr)
        Ep_te = pca.transform(Xe_te)
        m_esm = make_lgbm(len(tr), f_seed)
        m_esm.fit(np.hstack([X_chiral_tr, Ep_tr]), y_tr)
        oof_preds["Chiral_2D_LGBM_plus_ESM2_PCA16"][te] = m_esm.predict(np.hstack([X_chiral_te, Ep_te]))

        # 6. Combined Chiral 2D LightGBM + PAMPA-Transfer + Inside-Fold Top-K SAE
        m_both = make_lgbm(len(tr), f_seed)
        m_both.fit(np.hstack([X_chiral_tr, pt_tr, Zs_tr]), y_tr)
        oof_preds["Chiral_2D_LGBM_plus_PAMPA_and_SAE"][te] = m_both.predict(
            np.hstack([X_chiral_te, pt_te, Zs_te])
        )

    # Metrics: primary clamped [-8, -4], unclamped raw, and conflict-excluded sensitivity
    clean_mask = ~conflict_mask
    metrics_clamped = {m: compute_metrics(y_clamped, oof_preds[m]) for m in model_names}
    metrics_raw = {m: compute_metrics(y_raw, oof_preds[m]) for m in model_names}
    metrics_conflict_excluded = {
        m: compute_metrics(y_clamped[clean_mask], oof_preds[m][clean_mask]) for m in model_names
    }

    # 2,000-replicate paired stratified bootstrap comparisons on primary clamped target
    comparisons = {
        "Chiral_2D_vs_NonChiral_RF": paired_bootstrap_delta(
            y_clamped, oof_preds["Chiral_2D_LGBM"], oof_preds["NonChiral_2D_RF"], n_boot=N_BOOT, seed=SEED
        ),
        "PAMPA_Transfer_vs_Chiral_Scratch": paired_bootstrap_delta(
            y_clamped,
            oof_preds["Chiral_2D_LGBM_plus_PAMPA_Transfer"],
            oof_preds["Chiral_2D_LGBM"],
            n_boot=N_BOOT,
            seed=SEED,
        ),
        "TopK_SAE_vs_Chiral_Scratch": paired_bootstrap_delta(
            y_clamped,
            oof_preds["Chiral_2D_LGBM_plus_TopK_SAE"],
            oof_preds["Chiral_2D_LGBM"],
            n_boot=N_BOOT,
            seed=SEED,
        ),
        "ESM2_PCA16_vs_Chiral_Scratch": paired_bootstrap_delta(
            y_clamped,
            oof_preds["Chiral_2D_LGBM_plus_ESM2_PCA16"],
            oof_preds["Chiral_2D_LGBM"],
            n_boot=N_BOOT,
            seed=SEED,
        ),
        "PAMPA_and_SAE_vs_Chiral_Scratch": paired_bootstrap_delta(
            y_clamped,
            oof_preds["Chiral_2D_LGBM_plus_PAMPA_and_SAE"],
            oof_preds["Chiral_2D_LGBM"],
            n_boot=N_BOOT,
            seed=SEED,
        ),
    }

    logger.info("=== %s | %s (N=%d) ===", assay_name, split_name, n)
    for m in model_names:
        mc = metrics_clamped[m]
        logger.info(
            "  %-36s | R2=%.4f | MAE=%.4f | RMSE=%.4f | R=%.4f | rho=%.4f",
            m,
            mc["R2"],
            mc["MAE"],
            mc["RMSE"],
            mc["R"],
            mc["Spearman"],
        )
    for cname, cres in comparisons.items():
        d_r2 = cres["delta_R2"]
        d_mae = cres["delta_MAE"]
        logger.info(
            "  BOOT %-33s | dR2=%+.4f %s (p=%.5f) | dMAE=%+.4f %s (p=%.5f)",
            cname,
            d_r2["mean"],
            d_r2["ci95"],
            d_r2["p_value"],
            d_mae["mean"],
            d_mae["ci95"],
            d_mae["p_value"],
        )

    return {
        "n_total": int(n),
        "n_conflict_excluded": int(clean_mask.sum()),
        "sae_mean_train_recon_r2": round(float(np.mean(sae_recon_r2s)), 4),
        "metrics_clamped_neg8_neg4": metrics_clamped,
        "metrics_raw_unclamped": metrics_raw,
        "metrics_conflict_excluded_clamped": metrics_conflict_excluded,
        "paired_bootstrap_2000": comparisons,
    }


def main():
    t0 = time.time()
    logger = setup_logger()
    set_all_seeds(SEED)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        _ = torch.zeros(1, device=device)
    logger.info("Starting Rev1 Cell-Assay Transfer Benchmark | device=%s", device)

    ma_df = pd.read_csv(PROC_DIR / "multi_assay_all.csv")
    pampa_df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")

    # 1. Pre-flight hygiene & cross-assay audit
    assay_specs = [
        ("Caco-2", "logp_caco2"),
        ("RRCK", "logp_rrck"),
        ("MDCK", "logp_mdck"),
    ]
    target_dfs = {}
    audits = {}
    for name, col in assay_specs:
        df_sub, aud = audit_assay_subset(ma_df, pampa_df, name, col, logger)
        target_dfs[name] = df_sub
        audits[name] = aud

    # 2. Compute 2D features for PAMPA (once) and for each target cell assay
    logger.info("Computing 100%% open-source RDKit features for PAMPA (N=%d)...", len(pampa_df))
    _, X_pampa_fp_c, X_pampa_desc, _ = compute_features(pampa_df["canonical_smiles"].tolist(), logger)

    # 3. Full-coverage frozen LM embeddings (cached + GPU extraction for non-PAMPA cell peptides)
    lm_embs, emb_peak_vram_mb = get_full_lm_embeddings(target_dfs, pampa_df, device, logger)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    results = {
        "metadata": {
            "script": "src/run_rev1_cell_assay_transfer.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "n_bootstrap": N_BOOT,
            "n_folds": N_FOLDS,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "embedding_extraction_peak_vram_mb": emb_peak_vram_mb,
            "zero_leakage_protocol": (
                "PAMPA-Transfer LightGBM trained strictly on PAMPA peptides with ZERO canonical_smiles "
                "and ZERO connectivity_smiles overlap with the target cell assay (verified by runtime assert). "
                "StandardScaler, PCA, Top-K SAE, and Top-32 latent ranking fitted strictly inside each fold."
            ),
        },
        "dataset_audit": audits,
        "benchmarks": {},
    }

    # 4. Evaluate Caco-2 and RRCK (N >= 50) + Zero-Shot PAMPA transfer on MDCK (N = 40 < 50)
    for name, col in assay_specs:
        df_sub = target_dfs[name]
        X_fp_nc, X_fp_c, X_desc, fps_chiral = compute_features(df_sub["canonical_smiles"].tolist(), logger)
        pampa_pred, pt_info = fit_pampa_transfer_predictor(
            pampa_df, X_pampa_fp_c, X_pampa_desc, df_sub, X_fp_c, X_desc, logger
        )
        y_raw = df_sub[col].to_numpy(dtype=np.float64)
        y_clamped = np.clip(y_raw, -8.0, -4.0)
        conflict_mask = df_sub["is_conflict_any"].to_numpy(dtype=bool)

        if len(df_sub) < 50:
            # MDCK (N=40): below N>=50 threshold for 5-fold CV/OOD; report zero-shot PAMPA transfer
            zs_clamped = compute_metrics(y_clamped, pampa_pred)
            zs_raw = compute_metrics(y_raw, pampa_pred)
            logger.info(
                "[%s] N=%d < 50 threshold for 5-fold CV/OOD. Zero-Shot non-overlapping PAMPA transfer: "
                "R=%.4f, rho=%.4f, MAE=%.4f, R2=%.4f",
                name,
                len(df_sub),
                zs_clamped["R"],
                zs_clamped["Spearman"],
                zs_clamped["MAE"],
                zs_clamped["R2"],
            )
            results["benchmarks"][name] = {
                "evaluated_5fold_cv_ood": False,
                "reason": f"N={len(df_sub)} < 50 minimum threshold for reliable 5-fold CV/OOD.",
                "pampa_transfer_train_info": pt_info,
                "zero_shot_pampa_transfer_clamped": zs_clamped,
                "zero_shot_pampa_transfer_raw": zs_raw,
            }
            continue

        X_lm_all, X_esm2 = lm_embs[name]

        # Build splits
        strat_folds = build_stratified_folds(y_clamped, n_folds=N_FOLDS, seed=SEED)
        ood_folds, ood_stats = build_scaffold_ood_folds(fps_chiral, n_folds=N_FOLDS, logger=logger)

        res_strat = run_cv_benchmark(
            name,
            "5fold_Stratified_CV",
            strat_folds,
            y_clamped,
            y_raw,
            conflict_mask,
            X_fp_nc,
            X_fp_c,
            X_desc,
            X_lm_all,
            X_esm2,
            pampa_pred,
            device,
            logger,
        )
        res_ood = run_cv_benchmark(
            name,
            "5fold_Scaffold_OOD",
            ood_folds,
            y_clamped,
            y_raw,
            conflict_mask,
            X_fp_nc,
            X_fp_c,
            X_desc,
            X_lm_all,
            X_esm2,
            pampa_pred,
            device,
            logger,
        )

        results["benchmarks"][name] = {
            "evaluated_5fold_cv_ood": True,
            "pampa_transfer_train_info": pt_info,
            "scaffold_ood_split_stats": ood_stats,
            "5fold_Stratified_CV": res_strat,
            "5fold_Scaffold_OOD": res_ood,
        }

    sae_peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    )
    results["metadata"]["sae_training_peak_vram_mb"] = sae_peak_vram_mb
    results["metadata"]["elapsed_seconds"] = round(time.time() - t0, 2)

    out_path = OUT_DIR / "rev1_cell_assay_transfer.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved verified results -> %s (elapsed=%.1fs)", out_path, results["metadata"]["elapsed_seconds"])


if __name__ == "__main__":
    main()
