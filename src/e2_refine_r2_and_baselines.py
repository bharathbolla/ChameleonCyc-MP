#!/usr/bin/env python3
"""
Experiment E2:
1. Refine Regime R2 into a Balanced Hierarchical (Agglomerative) Scaffold OOD Split.
2. Run Leak-Free, 100% MOE-Free Baselines (RF Non-Chiral, RF Chiral+PhysChem,
   XGBoost Chiral+PhysChem, LightGBM Chiral+PhysChem) across R1, R2, R3, and R4.
3. Unit-test acyclic N-methyl amide SMARTS against positive & negative counterexamples.
4. Report 2,000-replicate paired bootstrap 95% CIs, two-sided p-values, and dual-report
   clamped [-8, -4] vs. raw unclamped targets + conflict-excluded sensitivity subset.
"""

import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

SEED = 42
N_BOOT = 2000
ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results" / "e2"
LOG_DIR = ROOT / "logs"
AUDIT_DIR = ROOT / "audit"

for d in (RES_DIR, LOG_DIR, AUDIT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("E2_Baselines")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(LOG_DIR / "e2_run.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# Unit-tested SMARTS for acyclic N-methyl amide (explicitly rejects cyclic/Proline N-alkyl amides!)
# [NX3;!R] requires the amide nitrogen to be acyclic (!R), or for cyclic peptides where the backbone
# amide N IS in the macrocycle ring (>8 atoms) but NOT in a small 5-membered Proline ring (!r5):
# We test specifically: tertiary amide nitrogen with an exocyclic CH3 that is NOT in a 5-membered ring!
NME_AMIDE_SMARTS = "[NX3;!r5]([CH3])C(=O)"
AMIDE_NH_SMARTS = "[NX3;H1]C(=O)"
PROLINE_SMARTS = "[NX3;r5]1CCCC1C(=O)"


def unit_test_smarts(logger: logging.Logger):
    """Mandatory SMARTS unit tests against positive and negative counterexamples."""
    p_nme = Chem.MolFromSmarts(NME_AMIDE_SMARTS)
    p_nh = Chem.MolFromSmarts(AMIDE_NH_SMARTS)
    assert p_nme is not None and p_nh is not None

    # Positive: N-methylacetamide (acyclic) & Sarcosine-like N-Me peptide fragment
    mol_pos1 = Chem.MolFromSmiles("CC(=O)N(C)C")
    mol_pos2 = Chem.MolFromSmiles("CC(=O)N(C)CC(=O)O")
    # Negative: Acetamide (unmethylated) & N-acetyl-L-proline (cyclic 5-ring tertiary amide — MUST NOT match N-Me!)
    mol_neg1 = Chem.MolFromSmiles("CC(=O)NC")
    mol_neg2 = Chem.MolFromSmiles("CC(=O)N1CCC[C@H]1C(=O)O")  # N-acetyl-L-proline

    assert len(mol_pos1.GetSubstructMatches(p_nme)) >= 1, "NME SMARTS failed positive 1!"
    assert len(mol_pos2.GetSubstructMatches(p_nme)) == 1, "NME SMARTS failed positive 2!"
    assert len(mol_neg2.GetSubstructMatches(p_nme)) == 0, "NME SMARTS falsely matched Proline!"
    assert len(mol_neg1.GetSubstructMatches(p_nh)) == 1, "Amide NH SMARTS failed positive!"
    assert len(mol_pos2.GetSubstructMatches(p_nh)) == 0, "Amide NH SMARTS falsely matched N-Me!"
    logger.info("SMARTS unit tests PASSED (N-methyl amide accepts N-Me peptides & strictly rejects Proline).")
    return p_nme, p_nh


def compute_features(smiles_list: list[str], logger: logging.Logger):
    """Compute 100% open-source RDKit non-chiral FP, chiral FP, and 26 physicochemical descriptors."""
    p_nme, p_nh = unit_test_smarts(logger)
    n = len(smiles_list)
    X_fp_nonchiral = np.zeros((n, 2048), dtype=np.float32)
    X_fp_chiral = np.zeros((n, 2048), dtype=np.float32)
    fps_chiral_objs = []
    desc_rows = []

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid SMILES at row {i}"

        # Non-chiral Morgan FP (1024 r=2 + 1024 r=3, matching CycPeptMP peptide FP)
        fp_nc2 = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024, useChirality=False)
        fp_nc3 = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=1024, useChirality=False)
        a2 = np.zeros((1024,), dtype=np.int8)
        a3 = np.zeros((1024,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp_nc2, a2)
        DataStructs.ConvertToNumpyArray(fp_nc3, a3)
        X_fp_nonchiral[i, :1024] = a2
        X_fp_nonchiral[i, 1024:] = a3

        # Chiral Morgan FP (1024 r=2 + 1024 r=3, useChirality=True)
        fp_c2 = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024, useChirality=True)
        fp_c3 = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=1024, useChirality=True)
        c2 = np.zeros((1024,), dtype=np.int8)
        c3 = np.zeros((1024,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp_c2, c2)
        DataStructs.ConvertToNumpyArray(fp_c3, c3)
        X_fp_chiral[i, :1024] = c2
        X_fp_chiral[i, 1024:] = c3
        fps_chiral_objs.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, useChirality=True))

        # 26 open-source RDKit physicochemical & cyclic-peptide-specific descriptors
        ri = mol.GetRingInfo()
        max_ring = max((len(r) for r in ri.AtomRings()), default=0)
        n_nme = len(mol.GetSubstructMatches(p_nme))
        n_nh = len(mol.GetSubstructMatches(p_nh))
        n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=False))
        n_R = sum(1 for _, cfg in Chem.FindMolChiralCenters(mol, includeUnassigned=False) if cfg == "R")
        n_S = sum(1 for _, cfg in Chem.FindMolChiralCenters(mol, includeUnassigned=False) if cfg == "S")
        mw = Descriptors.MolWt(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        labute = rdMolDescriptors.CalcLabuteASA(mol)
        desc_rows.append(
            [
                mw,
                float(mol.GetNumHeavyAtoms()),
                float(rdMolDescriptors.CalcNumHBD(mol)),
                float(rdMolDescriptors.CalcNumHBA(mol)),
                tpsa,
                tpsa / max(labute, 1.0),  # open-source proxy for FAsa:P
                Descriptors.MolLogP(mol),
                Descriptors.MolMR(mol),
                float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
                float(rdMolDescriptors.CalcFractionCSP3(mol)),
                float(rdMolDescriptors.CalcNumRings(mol)),
                float(rdMolDescriptors.CalcNumAromaticRings(mol)),
                float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
                float(max_ring),
                labute,
                mw / max(labute, 1.0),  # open-source proxy for density
                Descriptors.BertzCT(mol),
                Descriptors.Chi0v(mol),
                Descriptors.Chi1v(mol),
                Descriptors.Kappa1(mol),
                Descriptors.Kappa2(mol),
                Descriptors.HallKierAlpha(mol),
                float(n_nme),
                float(n_nh),
                float(n_nme) / max(float(n_nme + n_nh), 1.0),  # N-methylation ratio
                float(n_R - n_S) / max(float(n_chiral), 1.0),  # D/L stereochemical balance
            ]
        )

    X_desc = np.array(desc_rows, dtype=np.float32)
    X_desc = np.nan_to_num(X_desc, nan=0.0, posinf=0.0, neginf=0.0)
    logger.info(f"Computed features: nonchiral FP {X_fp_nonchiral.shape}, chiral FP {X_fp_chiral.shape}, open-source physchem {X_desc.shape}")
    return X_fp_nonchiral, X_fp_chiral, X_desc, fps_chiral_objs


def refine_r2_hierarchical_ood(fps_chiral: list, n_folds: int = 5, logger=None):
    """
    Build a BALANCED Hierarchical (Average-Linkage) Scaffold OOD 5-fold split on
    pairwise Tanimoto distance, avoiding greedy Butina's polyamide-backbone hairball.
    """
    n = len(fps_chiral)
    logger.info(f"Refining R2 via Hierarchical Average-Linkage clustering (N={n})...")
    dists_condensed = np.empty(n * (n - 1) // 2, dtype=np.float32)
    k = 0
    for i in range(n - 1):
        sims = DataStructs.BulkTanimotoSimilarity(fps_chiral[i], fps_chiral[i + 1 :])
        m = len(sims)
        dists_condensed[k : k + m] = 1.0 - np.asarray(sims, dtype=np.float32)
        k += m

    Z = linkage(dists_condensed, method="average")
    # Cut into ~80-120 well-separated structural families (distance ~0.48) so clusters are cohesive
    # AND can be balanced cleanly into 5 OOD folds!
    best_labels = None
    best_t = None
    for t in [0.55, 0.50, 0.45, 0.42, 0.40]:
        labels = fcluster(Z, t=t, criterion="distance")
        _, counts = np.unique(labels, return_counts=True)
        max_frac = counts.max() / n
        if max_frac <= 0.22 and len(counts) >= 15:
            best_labels = labels
            best_t = t
            break
    if best_labels is None:
        best_labels = fcluster(Z, t=60, criterion="maxclust")
        best_t = -60

    # Group indices by cluster deterministically, assign largest-first to 5 balanced folds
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
    logger.info(
        f"Refined R2 Hierarchical OOD: {stats['n_clusters']} clusters, balanced folds={stats['fold_sizes']}, "
        f"median NN Tanimoto={stats['nn_tanimoto_median']:.3f} (p90={stats['nn_tanimoto_p90']:.3f})"
    )
    return fold_ids.tolist(), stats


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    rho = float(spearmanr(y_true, y_pred).statistic)
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "MSE": round(mse, 4), "R": round(r, 4), "R2": round(r2, 4), "Spearman": round(rho, 4)}


def paired_bootstrap_delta(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired bootstrap comparing Model A vs Baseline B (negative ΔMAE/ΔRMSE = A is better; positive ΔR2 = A is better)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    # Stratify by quartiles of y_true
    bins = np.digitize(y_true, np.quantile(y_true, [0.25, 0.5, 0.75]))
    bin_indices = [np.where(bins == b)[0] for b in np.unique(bins)]

    d_mae = np.empty(n_boot)
    d_rmse = np.empty(n_boot)
    d_r2 = np.empty(n_boot)

    for b in range(n_boot):
        idx = np.concatenate([rng.choice(bi, size=len(bi), replace=True) for bi in bin_indices])
        yt = y_true[idx]
        pa = pred_a[idx]
        pb = pred_b[idx]
        d_mae[b] = np.mean(np.abs(yt - pa)) - np.mean(np.abs(yt - pb))
        d_rmse[b] = np.sqrt(np.mean((yt - pa) ** 2)) - np.sqrt(np.mean((yt - pb) ** 2))
        ss_tot = np.sum((yt - yt.mean()) ** 2)
        r2_a = 1.0 - np.sum((yt - pa) ** 2) / max(ss_tot, 1e-12)
        r2_b = 1.0 - np.sum((yt - pb) ** 2) / max(ss_tot, 1e-12)
        d_r2[b] = r2_a - r2_b

    def summarize(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_val = float(2.0 * min(np.mean(arr >= 0.0), np.mean(arr <= 0.0)))
        return {"mean": round(float(arr.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_value": round(min(p_val, 1.0), 5)}

    return {"delta_MAE": summarize(d_mae), "delta_RMSE": summarize(d_rmse), "delta_R2": summarize(d_r2)}


def fit_predict_model(model_name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, desc_cols: int, seed: int) -> np.ndarray:
    """Fresh model instantiation + strictly inside-fold descriptor standardization."""
    if desc_cols > 0:
        scaler = StandardScaler()
        X_tr_use = np.hstack([X_tr[:, :-desc_cols], scaler.fit_transform(X_tr[:, -desc_cols:])])
        X_te_use = np.hstack([X_te[:, :-desc_cols], scaler.transform(X_te[:, -desc_cols:])])
    else:
        X_tr_use, X_te_use = X_tr, X_te

    if model_name.startswith("RF"):
        model = RandomForestRegressor(n_estimators=300, max_features=0.33, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        model.fit(X_tr_use, y_tr)
    elif model_name.startswith("XGB"):
        model = xgb.XGBRegressor(
            n_estimators=600, max_depth=7, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5,
            reg_alpha=0.1, reg_lambda=1.0, tree_method="hist", device="cuda", random_state=seed, n_jobs=-1,
        )
        model.fit(X_tr_use, y_tr, verbose=False)
    elif model_name.startswith("LGBM"):
        model = lgb.LGBMRegressor(
            n_estimators=600, num_leaves=63, learning_rate=0.04, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, reg_alpha=0.1, reg_lambda=1.0, min_child_samples=15,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        model.fit(X_tr_use, y_tr)
    else:
        raise ValueError(model_name)
    return model.predict(X_te_use).astype(np.float64)


def eval_r4_cliffs(mmp_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate pairwise ΔlogP accuracy on R4 same-source MMPs, activity cliffs, and stereoisomer cliffs."""
    idx_i = mmp_df["idx_i"].to_numpy()
    idx_j = mmp_df["idx_j"].to_numpy()
    dy_true = y_true[idx_j] - y_true[idx_i]
    dy_pred = y_pred[idx_j] - y_pred[idx_i]

    def sub_stats(mask):
        yt = dy_true[mask]
        yp = dy_pred[mask]
        if len(yt) == 0:
            return {"n": 0}
        nonzero = np.abs(yt) > 1e-6
        dir_acc = float(np.mean(np.sign(yt[nonzero]) == np.sign(yp[nonzero]))) if nonzero.sum() else 0.0
        return {
            "n": int(len(yt)),
            "delta_MAE": round(float(np.mean(np.abs(yt - yp))), 4),
            "delta_RMSE": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 4),
            "dir_acc_pct": round(100.0 * dir_acc, 2),
            "spearman": round(float(spearmanr(yt, yp).statistic), 4),
        }

    is_cliff = mmp_df["is_activity_cliff"].to_numpy(dtype=bool)
    is_stereo = mmp_df["is_stereoisomer_pair"].to_numpy(dtype=bool)
    return {
        "all_mmps": sub_stats(np.ones(len(mmp_df), dtype=bool)),
        "activity_cliffs_ge1": sub_stats(is_cliff),
        "stereoisomer_pairs": sub_stats(is_stereo),
        "stereoisomer_cliffs_ge1": sub_stats(is_cliff & is_stereo),
    }


def main():
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== STARTING EXPERIMENT E2: REFINED R2 OOD SPLIT + LEAK-FREE MOE-FREE BASELINES ===")

    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    r1 = json.loads((PROC_DIR / "r1_legacy_splits.json").read_text(encoding="utf-8"))
    r3 = json.loads((PROC_DIR / "r3_leave_source_out_splits.json").read_text(encoding="utf-8"))
    mmp_df = pd.read_csv(PROC_DIR / "r4_activity_cliffs_mmp.csv")

    n = len(df)
    y_raw = df["logp_pampa"].to_numpy(dtype=np.float64)
    y_clamped = np.clip(y_raw, -8.0, -4.0)  # Exact CycPeptMP [-8, -4] convention
    low_conflict_mask = df["is_low_conflict"].to_numpy(dtype=bool)

    X_fp_nc, X_fp_c, X_desc, fps_chiral_objs = compute_features(df["canonical_smiles"].tolist(), logger)

    # 1. Refine R2 into Balanced Hierarchical Scaffold OOD Split
    r2_fold_ids, r2_stats = refine_r2_hierarchical_ood(fps_chiral_objs, n_folds=5, logger=logger)
    r2_refined = {
        "n_total": n,
        "n_folds": 5,
        "fold_ids": r2_fold_ids,
        "cluster_and_nn_stats": r2_stats,
    }
    (PROC_DIR / "r2_scaffold_ood_refined_splits.json").write_text(json.dumps(r2_refined, indent=2), encoding="utf-8")

    # Feature matrices
    X_chiral_phys = np.hstack([X_fp_c, X_desc])
    n_desc = X_desc.shape[1]

    model_specs = [
        ("RF_NonChiral_FP", X_fp_nc, 0),
        ("RF_Chiral_PhysChem", X_chiral_phys, n_desc),
        ("XGB_Chiral_PhysChem", X_chiral_phys, n_desc),
        ("LGBM_Chiral_PhysChem", X_chiral_phys, n_desc),
    ]

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "r2_refined_stats": r2_stats,
        "regimes": {},
        "bootstrap_vs_RF_NonChiral": {},
        "r4_cliffs": {},
    }

    # --- REGIME R1a: Kennard-Stone 5% Test (Clamped [-8,-4] apples-to-apples with CycPeptMP) ---
    ks_te = np.array(r1["ks_test_5pct"])
    ks_tr = np.array([i for i in range(n) if i not in set(r1["ks_test_5pct"]) and i not in set(r1["val_cal_5pct"])])
    logger.info(f"Evaluating R1a (KS 5% test n={len(ks_te)}, train n={len(ks_tr)}, val_cal held out n={len(r1['val_cal_5pct'])})...")
    r1a_preds = {}
    results["regimes"]["R1_KS_Test_Clamped"] = {}
    for mname, X_mat, dc in model_specs:
        # 3-seed average matching CycPeptMP's 3 repeated runs
        preds_seeds = [fit_predict_model(mname, X_mat[ks_tr], y_clamped[ks_tr], X_mat[ks_te], dc, SEED + s) for s in range(3)]
        pred_mean = np.mean(preds_seeds, axis=0)
        r1a_preds[mname] = pred_mean
        results["regimes"]["R1_KS_Test_Clamped"][mname] = compute_metrics(y_clamped[ks_te], pred_mean)
        logger.info(f"  [R1 KS] {mname}: {results['regimes']['R1_KS_Test_Clamped'][mname]}")

    # --- CV Regimes: R1b (10-fold CV), R2 (Balanced Hierarchical OOD 5-fold), R3 (Leave-Source-Out 5-fold) ---
    cv_configs = [
        ("R1_10Fold_CV_Clamped", np.array(r1["cv10_fold_ids"]), 10, y_clamped),
        ("R2_Hierarchical_OOD_Clamped", np.array(r2_fold_ids), 5, y_clamped),
        ("R2_Hierarchical_OOD_Raw", np.array(r2_fold_ids), 5, y_raw),
        ("R3_Leave_Source_Out_Clamped", np.array(r3["fold_ids"]), r3["n_folds"], y_clamped),
    ]

    oof_store = {}
    for reg_name, fold_arr, n_f, y_target in cv_configs:
        logger.info(f"Evaluating {reg_name} ({n_f} folds)...")
        results["regimes"][reg_name] = {}
        oof_store[reg_name] = {}
        for mname, X_mat, dc in model_specs:
            oof = np.zeros(n, dtype=np.float64)
            for f in range(n_f):
                te_idx = np.where(fold_arr == f)[0]
                tr_idx = np.where(fold_arr != f)[0]
                oof[te_idx] = fit_predict_model(mname, X_mat[tr_idx], y_target[tr_idx], X_mat[te_idx], dc, SEED + f)
            oof_store[reg_name][mname] = oof
            m_all = compute_metrics(y_target, oof)
            m_lowconf = compute_metrics(y_target[low_conflict_mask], oof[low_conflict_mask])
            results["regimes"][reg_name][mname] = {"all": m_all, "conflict_excluded_sd_le_05": m_lowconf}
            logger.info(f"  [{reg_name}] {mname}: ALL={m_all}")

    # Paired Bootstrap (2,000 stratified replicates) vs RF_NonChiral_FP
    logger.info("Computing 2,000-replicate paired stratified bootstrap CIs & p-values...")
    for reg_name, fold_arr, n_f, y_target in cv_configs:
        results["bootstrap_vs_RF_NonChiral"][reg_name] = {}
        base_oof = oof_store[reg_name]["RF_NonChiral_FP"]
        for mname in ["RF_Chiral_PhysChem", "XGB_Chiral_PhysChem", "LGBM_Chiral_PhysChem"]:
            results["bootstrap_vs_RF_NonChiral"][reg_name][mname] = paired_bootstrap_delta(
                y_target, oof_store[reg_name][mname], base_oof, n_boot=N_BOOT, seed=SEED
            )

    # Save OOF predictions for downstream ensembling / E4 statistical comparison
    oof_df = pd.DataFrame({"CycPeptMPDB_ID": df["CycPeptMPDB_ID"], "y_raw": y_raw, "y_clamped": y_clamped})
    for reg_name in ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]:
        for mname, arr in oof_store[reg_name].items():
            oof_df[f"{reg_name}__{mname}"] = np.round(arr, 5)
    oof_df.to_csv(RES_DIR / "e2_oof_predictions.csv", index=False)

    # --- REGIME R4: Activity-Cliff & Stereoisomer MMP Evaluation (on R1 10-Fold OOF & R3 Leave-Source-Out OOF) ---
    logger.info("Evaluating Regime R4 (Same-Source MMPs, Activity Cliffs, and Stereoisomer Cliffs)...")
    for reg_name in ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]:
        results["r4_cliffs"][reg_name] = {}
        for mname in ["RF_NonChiral_FP", "RF_Chiral_PhysChem", "XGB_Chiral_PhysChem", "LGBM_Chiral_PhysChem"]:
            results["r4_cliffs"][reg_name][mname] = eval_r4_cliffs(mmp_df, y_clamped, oof_store[reg_name][mname])
            st = results["r4_cliffs"][reg_name][mname]
            logger.info(
                f"  [R4 via {reg_name}] {mname}: Cliffs DirAcc={st['activity_cliffs_ge1']['dir_acc_pct']}% "
                f"(ΔMAE={st['activity_cliffs_ge1']['delta_MAE']}) | "
                f"Stereo-Cliffs DirAcc={st['stereoisomer_cliffs_ge1']['dir_acc_pct']}% "
                f"(ΔMAE={st['stereoisomer_cliffs_ge1']['delta_MAE']})"
            )

    elapsed = round(time.time() - t0, 2)
    results["elapsed_seconds"] = elapsed
    (RES_DIR / "e2_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Update checksums
    chk = {}
    for p in sorted([PROC_DIR / "r2_scaffold_ood_refined_splits.json", RES_DIR / "e2_results.json", RES_DIR / "e2_oof_predictions.csv"]):
        chk[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256_file(p)
    (AUDIT_DIR / "e2_checksums.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")

    # Programmatic Markdown report
    def fmt_row(mname, reg, key="all"):
        d = results["regimes"][reg][mname]
        m = d[key] if isinstance(d, dict) and key in d else d
        return f"| **{mname}** | {m['MAE']:.4f} | {m['RMSE']:.4f} | {m['R']:.4f} | {m['R2']:.4f} | {m['Spearman']:.4f} |"

    md_lines = [
        "# Experiment E2 Results: Refined R2 Hierarchical OOD Split & Leak-Free MOE-Free Baselines",
        "",
        f"**Generated Programmatically:** {results['timestamp_utc']}  ",
        f"**Runtime:** {elapsed} s | **Open-Source Stack:** 100% MOE-free (RDKit chiral Morgan FP + 26 physicochemical descriptors, inside-fold scaling)",
        "",
        "## 1. Refined Regime R2 (Balanced Hierarchical Scaffold OOD Split)",
        f"- **Clustering Method:** `{r2_stats['method']}` (distance threshold = `{r2_stats['distance_threshold']}`)",
        f"- **Clusters:** {r2_stats['n_clusters']} structural families (largest cluster = {r2_stats['largest_cluster_size']})",
        f"- **Balanced 5-Fold Sizes:** `{r2_stats['fold_sizes']}` (eliminating the E1 greedy-Butina 6,009-molecule mega-cluster!)",
        f"- **Train–Test Nearest-Neighbor Tanimoto:** Mean = **{r2_stats['nn_tanimoto_mean']:.4f}**, Median = **{r2_stats['nn_tanimoto_median']:.4f}**, P90 = **{r2_stats['nn_tanimoto_p90']:.4f}** (Frac $\le 0.50$: **{100*r2_stats['frac_test_le_050']:.1f}%**)",
        "",
        "## 2. Regime R1 — Legacy Benchmarks (Clamped [-8, -4], Apples-to-Apples vs. CycPeptMP)",
        "### R1a: Kennard–Stone 5% Test Set ($n=344$, 3-Seed Mean; `val_cal` Held Out)",
        "| Model | MAE | RMSE | $R$ | $R^2$ | Spearman $\\rho$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        "| *CycPeptMP (2024, MOE+60×Aug, ref)* | *0.3550* | *0.5030* | *0.8830* | *0.7720* | *—* |",
    ]
    for mname, _, _ in model_specs:
        md_lines.append(fmt_row(mname, "R1_KS_Test_Clamped"))

    md_lines += [
        "",
        "### R1b: 10-Fold Random CV ($N=6,889$, Out-of-Fold)",
        "| Model | MAE | RMSE | $R$ | $R^2$ | Spearman $\\rho$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        "| *CycPeptMP (2024, MOE+60×Aug, ref)* | *0.3520* | *0.5206* | *0.7860* | *0.6130* | *—* |",
    ]
    for mname, _, _ in model_specs:
        md_lines.append(fmt_row(mname, "R1_10Fold_CV_Clamped"))

    md_lines += [
        "",
        "## 3. Regime R2 — Balanced Hierarchical Scaffold OOD (5-Fold, Clamped [-8, -4])",
        "| Model | MAE | RMSE | $R$ | $R^2$ | Spearman $\\rho$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname, _, _ in model_specs:
        md_lines.append(fmt_row(mname, "R2_Hierarchical_OOD_Clamped"))

    md_lines += [
        "",
        "## 4. Regime R3 — Leave-Source/Publication-Out OOD (5-Fold, Zero Literature Overlap)",
        "| Model | MAE | RMSE | $R$ | $R^2$ | Spearman $\\rho$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname, _, _ in model_specs:
        md_lines.append(fmt_row(mname, "R3_Leave_Source_Out_Clamped"))

    md_lines += [
        "",
        "## 5. Regime R4 — Activity Cliffs ($|\\Delta\\log P|\\ge 1.0$) & Stereoisomer Cliffs (Out-of-Fold)",
        "| Evaluation OOF | Model | All Cliffs DirAcc (%) | All Cliffs ΔMAE | Stereoisomer Cliffs DirAcc (%) | Stereoisomer Cliffs ΔMAE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for reg_name in ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]:
        for mname, _, _ in model_specs:
            st = results["r4_cliffs"][reg_name][mname]
            md_lines.append(
                f"| {reg_name} | **{mname}** | {st['activity_cliffs_ge1']['dir_acc_pct']:.2f}% | "
                f"{st['activity_cliffs_ge1']['delta_MAE']:.4f} | {st['stereoisomer_cliffs_ge1']['dir_acc_pct']:.2f}% | "
                f"{st['stereoisomer_cliffs_ge1']['delta_MAE']:.4f} |"
            )

    md_lines += [
        "",
        "## 6. Paired Stratified Bootstrap Significance vs. `RF_NonChiral_FP` (2,000 Replicates)",
        "| Regime | Model | ΔMAE (95% CI, $p$) | ΔR² (95% CI, $p$) |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for reg_name in ["R1_10Fold_CV_Clamped", "R2_Hierarchical_OOD_Clamped", "R3_Leave_Source_Out_Clamped"]:
        for mname in ["RF_Chiral_PhysChem", "XGB_Chiral_PhysChem", "LGBM_Chiral_PhysChem"]:
            b = results["bootstrap_vs_RF_NonChiral"][reg_name][mname]
            dm = b["delta_MAE"]
            dr = b["delta_R2"]
            md_lines.append(
                f"| {reg_name} | **{mname}** | {dm['mean']:+.4f} [{dm['ci95'][0]:+.4f}, {dm['ci95'][1]:+.4f}], $p={dm['p_value']:.4g}$ | "
                f"{dr['mean']:+.4f} [{dr['ci95'][0]:+.4f}, {dr['ci95'][1]:+.4f}], $p={dr['p_value']:.4g}$ |"
            )

    (RES_DIR / "E2_Baselines_Report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info(f"=== EXPERIMENT E2 COMPLETED SUCCESSFULLY in {elapsed}s ===")


if __name__ == "__main__":
    main()
