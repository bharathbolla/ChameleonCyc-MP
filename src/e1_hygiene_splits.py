#!/usr/bin/env python3
"""
Experiment E1: Pre-Flight Data Hygiene, Inter-Lab Conflict Audit, and 4-Regime
OOD / Activity-Cliff Benchmark Split Construction for CycPeptMPDB.

Adheres strictly to Scientific Research Rigor & Verification Rules:
- Relative Path(__file__) resolution (zero hardcoded machine paths).
- Canonical RDKit stereochemistry-preserving SMILES normalization.
- Programmatic physicochemical descriptor calculation.
- Explicit audit of duplicates, stereoisomers, left-censoring, and inter-lab conflicts.
- Deterministic sorting and fixed RNG seeds throughout.
- Dedicated `val_cal` calibration partition (never conflated with test sets).
"""

import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.ML.Cluster import Butina
from sklearn.model_selection import GroupKFold, KFold

RDLogger.DisableLog("rdApp.*")

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results" / "e1"
LOG_DIR = ROOT / "logs"
AUDIT_DIR = ROOT / "audit"

for d in (PROC_DIR, RES_DIR, LOG_DIR, AUDIT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("E1_Hygiene_Splits")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(LOG_DIR / "e1_run.log", mode="w", encoding="utf-8")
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


def find_raw_csv() -> Path:
    candidates = sorted(RAW_DIR.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV file found in {RAW_DIR}")
    # Prefer the largest CSV (full CycPeptMPDB_Peptide_All.csv)
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]


def canonicalize_row(smiles_raw: str):
    if not isinstance(smiles_raw, str):
        return None
    s_clean = " ".join(smiles_raw.strip().split())
    mol = Chem.MolFromSmiles(s_clean)
    if mol is None:
        return None
    can_iso = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    can_flat = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    mw = float(Descriptors.MolWt(mol))
    heavy = int(mol.GetNumHeavyAtoms())
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    logp = float(Descriptors.MolLogP(mol))
    rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    max_ring = max((len(r) for r in atom_rings), default=0)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    return {
        "canonical_smiles": can_iso,
        "connectivity_smiles": can_flat,
        "mw_calc": mw,
        "heavy_atoms_calc": heavy,
        "hbd_calc": hbd,
        "hba_calc": hba,
        "tpsa_calc": tpsa,
        "mollogp_calc": logp,
        "rotbonds_calc": rotb,
        "max_ring_size": max_ring,
        "fp": fp,
    }


def kennard_stone_indices(X: np.ndarray, n_select: int, logger: logging.Logger) -> list[int]:
    """Deterministic Kennard-Stone selection maximizing pairwise Euclidean distance."""
    n = X.shape[0]
    logger.info(f"Running Kennard-Stone on N={n}, selecting {n_select} points...")
    # Compute squared Euclidean distance matrix efficiently: ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    sq_norms = np.sum(X * X, axis=1, keepdims=True)
    # Start from the pair with maximum Euclidean distance (or farthest from centroid for speed & determinism)
    centroid = X.mean(axis=0, keepdims=True)
    d_cent = np.sum((X - centroid) ** 2, axis=1)
    first = int(np.argmax(d_cent))
    selected = [first]
    min_dist = np.sum((X - X[first]) ** 2, axis=1)
    min_dist[first] = -1.0

    for _ in range(1, n_select):
        nxt = int(np.argmax(min_dist))
        selected.append(nxt)
        d_new = np.sum((X - X[nxt]) ** 2, axis=1)
        min_dist = np.minimum(min_dist, d_new)
        min_dist[selected] = -1.0

    return selected


def build_butina_ood_folds(fps: list, cutoff_sim: float = 0.40, n_folds: int = 5, logger=None):
    """
    Cluster molecules via Butina at Tanimoto similarity >= cutoff_sim
    (distance threshold = 1 - cutoff_sim), then assign whole clusters
    greedily (largest-first) to n_folds balanced OOD folds.
    """
    n = len(fps)
    dist_thresh = 1.0 - cutoff_sim
    if logger:
        logger.info(f"Computing pairwise Tanimoto distances for Butina clustering (N={n}, sim_cutoff={cutoff_sim})...")
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1.0 - s for s in sims])

    clusters = Butina.ClusterData(dists, n, dist_thresh, isDistData=True)
    # Deterministic sort: largest cluster first, then lowest member index
    clusters = sorted([sorted(list(c)) for c in clusters], key=lambda c: (-len(c), c[0]))

    fold_lists = [[] for _ in range(n_folds)]
    for cl in clusters:
        target_fold = int(np.argmin([len(fl) for fl in fold_lists]))
        fold_lists[target_fold].extend(cl)

    fold_ids = np.full(n, -1, dtype=int)
    for f_idx, members in enumerate(fold_lists):
        for m in members:
            fold_ids[m] = f_idx
    assert np.all(fold_ids >= 0), "Unassigned molecules in Butina OOD folds!"

    # Audit nearest-neighbor Tanimoto similarity between each test fold and its train folds
    nn_sims = []
    for f_idx in range(n_folds):
        test_idx = np.where(fold_ids == f_idx)[0]
        train_idx = np.where(fold_ids != f_idx)[0]
        train_fps = [fps[i] for i in train_idx]
        for ti in test_idx:
            sims = DataStructs.BulkTanimotoSimilarity(fps[ti], train_fps)
            nn_sims.append(float(max(sims)))
    nn_arr = np.array(nn_sims)
    stats = {
        "n_clusters": len(clusters),
        "largest_cluster_size": len(clusters[0]),
        "singleton_clusters": int(sum(1 for c in clusters if len(c) == 1)),
        "fold_sizes": [int(len(fl)) for fl in fold_lists],
        "nn_tanimoto_mean": float(nn_arr.mean()),
        "nn_tanimoto_median": float(np.median(nn_arr)),
        "nn_tanimoto_p90": float(np.percentile(nn_arr, 90)),
        "nn_tanimoto_max": float(nn_arr.max()),
        "frac_test_le_040": float(np.mean(nn_arr <= 0.40)),
        "frac_test_le_050": float(np.mean(nn_arr <= 0.50)),
    }
    return fold_ids.tolist(), stats


def mine_same_source_mmps(df: pd.DataFrame, fps: list, sim_thresh: float = 0.70, logger=None):
    """
    Mine matched molecular pairs (MMPs) within the SAME Source/publication
    (canceling inter-lab offset noise) with either:
      - Tanimoto similarity >= sim_thresh, OR
      - Exact stereoisomer/epimer pair (identical connectivity_smiles, different canonical_smiles).
    """
    rows = []
    grouped = df.groupby("Source", sort=True)
    for src, grp in grouped:
        idxs = grp.index.to_list()
        if len(idxs) < 2:
            continue
        vals = grp["logp_pampa"].to_numpy(dtype=float)
        can_s = grp["canonical_smiles"].to_list()
        flat_s = grp["connectivity_smiles"].to_list()
        sub_fps = [fps[i] for i in idxs]
        m = len(idxs)
        for a in range(m):
            sims = DataStructs.BulkTanimotoSimilarity(sub_fps[a], sub_fps[a + 1 :])
            for offset, sim in enumerate(sims):
                b = a + 1 + offset
                is_stereo = (flat_s[a] == flat_s[b]) and (can_s[a] != can_s[b])
                if sim >= sim_thresh or is_stereo:
                    dy = float(vals[b] - vals[a])
                    rows.append(
                        {
                            "idx_i": int(idxs[a]),
                            "idx_j": int(idxs[b]),
                            "id_i": str(df.loc[idxs[a], "CycPeptMPDB_ID"]),
                            "id_j": str(df.loc[idxs[b], "CycPeptMPDB_ID"]),
                            "Source": str(src),
                            "logp_i": float(vals[a]),
                            "logp_j": float(vals[b]),
                            "delta_logp": dy,
                            "abs_delta_logp": abs(dy),
                            "tanimoto": round(float(sim), 4),
                            "is_stereoisomer_pair": bool(is_stereo),
                            "is_activity_cliff": bool(abs(dy) >= 1.0),
                        }
                    )
    mmp_df = pd.DataFrame(rows)
    if logger:
        logger.info(
            f"Mined {len(mmp_df):,} same-source MMPs | Activity cliffs (|ΔlogP|>=1.0): "
            f"{int(mmp_df['is_activity_cliff'].sum()) if len(mmp_df) else 0:,} | "
            f"Stereoisomer pairs: {int(mmp_df['is_stereoisomer_pair'].sum()) if len(mmp_df) else 0:,}"
        )
    return mmp_df


def main():
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== STARTING EXPERIMENT E1: PRE-FLIGHT HYGIENE & 4-REGIME BENCHMARK SPLITS ===")

    raw_csv = find_raw_csv()
    raw_sha = sha256_file(raw_csv)
    logger.info(f"Raw dataset: {raw_csv.name} ({raw_csv.stat().st_size:,} bytes, SHA256={raw_sha})")

    df_raw = pd.read_csv(raw_csv, low_memory=False)
    logger.info(f"Loaded raw shape: {df_raw.shape} | Columns (first 15): {list(df_raw.columns[:15])}")

    # Detect key columns flexibly across CycPeptMPDB v1.0 / v1.2 schemas
    col_map = {c.lower(): c for c in df_raw.columns}
    smiles_col = col_map.get("smiles")
    id_col = col_map.get("cycpeptmpdb_id") or col_map.get("id") or df_raw.columns[0]
    pampa_col = col_map.get("pampa")
    caco2_col = col_map.get("caco2")
    mdck_col = col_map.get("mdck")
    rrck_col = col_map.get("rrck")
    source_col = col_map.get("source")
    year_col = col_map.get("year")
    helm_col = col_map.get("helm")
    shape_col = col_map.get("structurally_unique_id") or col_map.get("shape")

    assert smiles_col is not None, f"SMILES column not found in {list(df_raw.columns)}"
    assert pampa_col is not None, f"PAMPA column not found in {list(df_raw.columns)}"

    # 1. Canonicalization & programmatic descriptors
    logger.info("Canonicalizing SMILES and computing programmatic RDKit physicochemical properties...")
    parsed_records = []
    failed_rows = []
    fps_all = []
    for row_idx, smi in enumerate(df_raw[smiles_col].tolist()):
        res = canonicalize_row(smi)
        if res is None:
            failed_rows.append(row_idx)
            parsed_records.append(None)
            fps_all.append(None)
        else:
            fp = res.pop("fp")
            parsed_records.append(res)
            fps_all.append(fp)

    valid_mask = [r is not None for r in parsed_records]
    df_valid = df_raw.loc[valid_mask].copy().reset_index(drop=True)
    desc_df = pd.DataFrame([r for r in parsed_records if r is not None])
    fps_valid = [fp for fp in fps_all if fp is not None]
    for c in desc_df.columns:
        df_valid[c] = desc_df[c].values

    # Normalize assay numeric columns
    assay_cols = {}
    for name, col in [("PAMPA", pampa_col), ("Caco2", caco2_col), ("MDCK", mdck_col), ("RRCK", rrck_col)]:
        if col is not None:
            df_valid[f"logp_{name.lower()}"] = pd.to_numeric(df_valid[col], errors="coerce")
            assay_cols[name] = f"logp_{name.lower()}"

    df_valid["CycPeptMPDB_ID"] = df_valid[id_col].astype(str)
    df_valid["Source"] = df_valid[source_col].astype(str).str.strip() if source_col else "Unknown"
    df_valid["Year"] = pd.to_numeric(df_valid[year_col], errors="coerce") if year_col else np.nan
    if helm_col:
        df_valid["HELM_clean"] = df_valid[helm_col].astype(str).str.strip()

    logger.info(
        f"SMILES parsing: {len(df_valid):,} valid / {len(failed_rows)} failed | "
        f"Unique canonical SMILES: {df_valid['canonical_smiles'].nunique():,} | "
        f"Unique connectivity SMILES: {df_valid['connectivity_smiles'].nunique():,}"
    )

    # Save full multi-assay table
    multi_assay_path = PROC_DIR / "multi_assay_all.csv"
    keep_cols = [
        "CycPeptMPDB_ID", "Source", "Year", "canonical_smiles", "connectivity_smiles",
        "mw_calc", "heavy_atoms_calc", "hbd_calc", "hba_calc", "tpsa_calc", "mollogp_calc",
        "rotbonds_calc", "max_ring_size",
    ] + [c for c in ["HELM_clean"] if c in df_valid.columns] + list(assay_cols.values())
    df_valid[keep_cols].to_csv(multi_assay_path, index=False)

    # Assay counts summary
    assay_summary = {
        name: int(df_valid[col].notna().sum()) for name, col in assay_cols.items()
    }
    logger.info(f"Assay non-null entries: {assay_summary}")

    # 2. PAMPA hygiene, duplicate & inter-lab conflict audit
    pampa_mask = df_valid["logp_pampa"].notna().to_numpy()
    df_pampa_raw = df_valid.loc[pampa_mask].copy().reset_index(drop=True)
    fps_pampa_raw = [fp for fp, m in zip(fps_valid, pampa_mask) if m]

    # Exact duplicate & replicate conflict analysis on canonical_smiles
    dup_groups = df_pampa_raw.groupby("canonical_smiles", sort=True)
    n_unique_pampa = len(dup_groups)
    n_dup_rows = len(df_pampa_raw) - n_unique_pampa

    conflict_records = []
    canonical_rows = []
    canonical_fps = []

    # Map canonical_smiles -> first fp index
    first_idx_map = {}
    for idx, smi in enumerate(df_pampa_raw["canonical_smiles"].tolist()):
        if smi not in first_idx_map:
            first_idx_map[smi] = idx

    for smi, grp in dup_groups:
        # Sort deterministically by Year (ascending, NaN first), then CycPeptMPDB_ID
        grp_sorted = grp.sort_values(by=["Year", "CycPeptMPDB_ID"], ascending=[True, True], na_position="first")
        vals = grp_sorted["logp_pampa"].to_numpy(dtype=float)
        n_rep = len(vals)
        sd_val = float(np.std(vals, ddof=1)) if n_rep > 1 else 0.0
        rng_val = float(np.max(vals) - np.min(vals)) if n_rep > 1 else 0.0
        mean_val = float(np.mean(vals))
        median_val = float(np.median(vals))
        latest_row = grp_sorted.iloc[-1].to_dict()
        latest_val = float(latest_row["logp_pampa"])

        if n_rep > 1:
            conflict_records.append(
                {
                    "canonical_smiles": smi,
                    "n_replicates": n_rep,
                    "sources": "; ".join(sorted(set(grp_sorted["Source"].astype(str)))),
                    "min_logp": float(np.min(vals)),
                    "max_logp": float(np.max(vals)),
                    "range_logp": round(rng_val, 4),
                    "sd_logp": round(sd_val, 4),
                    "mean_logp": round(mean_val, 4),
                    "latest_logp": round(latest_val, 4),
                }
            )

        latest_row["n_replicates"] = n_rep
        latest_row["interlab_sd"] = round(sd_val, 4)
        latest_row["interlab_range"] = round(rng_val, 4)
        latest_row["logp_pampa_mean"] = round(mean_val, 4)
        latest_row["logp_pampa_median"] = round(median_val, 4)
        latest_row["is_censored_le_neg8"] = bool(latest_val <= -8.0)
        latest_row["is_unmeasured_neg10"] = bool(latest_val <= -9.99)
        latest_row["is_low_conflict"] = bool(sd_val <= 0.5)
        canonical_rows.append(latest_row)
        canonical_fps.append(fps_pampa_raw[first_idx_map[smi]])

    df_pampa = pd.DataFrame(canonical_rows).reset_index(drop=True)
    df_conflicts = pd.DataFrame(conflict_records)
    if len(df_conflicts):
        df_conflicts = df_conflicts.sort_values(by=["range_logp", "n_replicates"], ascending=[False, False]).reset_index(drop=True)
    df_conflicts.to_csv(PROC_DIR / "pampa_interlab_conflicts.csv", index=False)

    # Save canonical + replicate-audited datasets
    out_cols = [
        "CycPeptMPDB_ID", "Source", "Year", "canonical_smiles", "connectivity_smiles",
        "logp_pampa", "logp_pampa_mean", "logp_pampa_median", "n_replicates",
        "interlab_sd", "interlab_range", "is_censored_le_neg8", "is_unmeasured_neg10",
        "is_low_conflict", "mw_calc", "heavy_atoms_calc", "hbd_calc", "hba_calc",
        "tpsa_calc", "mollogp_calc", "rotbonds_calc", "max_ring_size",
    ]
    df_pampa[out_cols].to_csv(PROC_DIR / "pampa_canonical_audited.csv", index=False)

    n_cens_le8 = int(df_pampa["is_censored_le_neg8"].sum())
    n_unmeas_10 = int(df_pampa["is_unmeasured_neg10"].sum())
    n_gt_neg4 = int((df_pampa["logp_pampa"] > -4.0).sum())
    n_high_conflict = int((~df_pampa["is_low_conflict"]).sum())

    logger.info(
        f"PAMPA deduplicated: N={len(df_pampa):,} unique canonical SMILES (from {len(df_pampa_raw):,} raw rows; "
        f"{n_dup_rows:,} duplicate rows across {len(df_conflicts):,} multi-entry peptides; "
        f"{n_high_conflict} high-conflict peptides with SD>0.5)"
    )
    logger.info(
        f"Censoring audit: logP <= -8.0: {n_cens_le8} ({100*n_cens_le8/len(df_pampa):.2f}%) | "
        f"logP == -10.0: {n_unmeas_10} ({100*n_unmeas_10/len(df_pampa):.2f}%) | logP > -4.0: {n_gt_neg4}"
    )

    # Convert Morgan FPs to compact numpy float32 matrix for KS
    n_mol = len(df_pampa)
    X_fp = np.zeros((n_mol, 2048), dtype=np.float32)
    for i, fp in enumerate(canonical_fps):
        arr = np.zeros((2048,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        X_fp[i] = arr

    # 3. REGIME R1: Legacy Kennard-Stone 5% Test + val_cal + 10-Fold Random CV
    n_test_ks = int(round(0.05 * n_mol))
    ks_test_idx = kennard_stone_indices(X_fp, n_test_ks, logger)
    ks_test_set = set(ks_test_idx)
    rem_idx = [i for i in range(n_mol) if i not in ks_test_set]
    rng = np.random.default_rng(SEED)
    rem_perm = rng.permutation(rem_idx).tolist()
    n_val = n_test_ks
    val_1 = sorted(rem_perm[:n_val])
    val_2 = sorted(rem_perm[n_val : 2 * n_val])
    val_cal = sorted(rem_perm[2 * n_val : 3 * n_val])
    train_core = sorted(rem_perm[3 * n_val :])

    kf10 = KFold(n_splits=10, shuffle=True, random_state=SEED)
    cv10_folds = np.full(n_mol, -1, dtype=int)
    for f_idx, (_, test_i) in enumerate(kf10.split(np.arange(n_mol))):
        cv10_folds[test_i] = f_idx

    r1_splits = {
        "n_total": n_mol,
        "seed": SEED,
        "ks_test_5pct": sorted(ks_test_idx),
        "val_1_5pct": val_1,
        "val_2_5pct": val_2,
        "val_cal_5pct": val_cal,
        "train_core_80pct": train_core,
        "cv10_fold_ids": cv10_folds.tolist(),
    }
    assert len(set(ks_test_idx) & set(val_cal)) == 0, "Overlap between KS test and val_cal!"
    assert len(set(ks_test_idx) & set(train_core)) == 0, "Overlap between KS test and train_core!"
    (PROC_DIR / "r1_legacy_splits.json").write_text(json.dumps(r1_splits, indent=2), encoding="utf-8")
    logger.info(f"Saved R1 splits: KS test={len(ks_test_idx)}, val_cal={len(val_cal)}, 10-fold CV ready.")

    # 4. REGIME R2: Strict Scaffold-Cluster OOD (Butina Tanimoto <= 0.40, 5-fold)
    r2_fold_ids, r2_stats = build_butina_ood_folds(canonical_fps, cutoff_sim=0.40, n_folds=5, logger=logger)
    r2_splits = {
        "n_total": n_mol,
        "similarity_cutoff": 0.40,
        "n_folds": 5,
        "fold_ids": r2_fold_ids,
        "cluster_and_nn_stats": r2_stats,
    }
    (PROC_DIR / "r2_scaffold_ood_splits.json").write_text(json.dumps(r2_splits, indent=2), encoding="utf-8")
    logger.info(
        f"Saved R2 Scaffold OOD splits: {r2_stats['n_clusters']} clusters | "
        f"Median train-test NN Tanimoto={r2_stats['nn_tanimoto_median']:.3f} | "
        f"Frac <= 0.40: {100*r2_stats['frac_test_le_040']:.1f}%"
    )

    # 5. REGIME R3: Leave-One-Source/Publication-Out (5-fold GroupKFold by Source)
    sources = df_pampa["Source"].astype(str).to_numpy()
    n_unique_sources = len(np.unique(sources))
    gkf = GroupKFold(n_splits=min(5, n_unique_sources))
    r3_fold_ids = np.full(n_mol, -1, dtype=int)
    for f_idx, (_, test_i) in enumerate(gkf.split(np.arange(n_mol), groups=sources)):
        r3_fold_ids[test_i] = f_idx
    # Verify zero source leakage across folds
    for f_idx in range(min(5, n_unique_sources)):
        src_test = set(sources[r3_fold_ids == f_idx])
        src_train = set(sources[r3_fold_ids != f_idx])
        assert len(src_test & src_train) == 0, f"Source leakage detected in R3 fold {f_idx}!"

    r3_fold_sizes = [int(np.sum(r3_fold_ids == f)) for f in range(min(5, n_unique_sources))]
    r3_splits = {
        "n_total": n_mol,
        "n_unique_sources": int(n_unique_sources),
        "n_folds": int(min(5, n_unique_sources)),
        "fold_ids": r3_fold_ids.tolist(),
        "fold_sizes": r3_fold_sizes,
    }
    (PROC_DIR / "r3_leave_source_out_splits.json").write_text(json.dumps(r3_splits, indent=2), encoding="utf-8")
    logger.info(f"Saved R3 Leave-Source-Out splits: {n_unique_sources} sources across 5 zero-overlap folds {r3_fold_sizes}.")

    # 6. REGIME R4: Same-Source Matched Molecular Pairs & Activity Cliffs
    mmp_df = mine_same_source_mmps(df_pampa, canonical_fps, sim_thresh=0.70, logger=logger)
    mmp_df.to_csv(PROC_DIR / "r4_activity_cliffs_mmp.csv", index=False)

    # 7. Compile Master JSON Summary & Audit Trail
    elapsed = round(time.time() - t0, 2)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "raw_file": raw_csv.name,
        "raw_sha256": raw_sha,
        "raw_rows": int(len(df_raw)),
        "valid_smiles_rows": int(len(df_valid)),
        "failed_smiles_rows": int(len(failed_rows)),
        "assay_entry_counts": assay_summary,
        "pampa_raw_rows": int(len(df_pampa_raw)),
        "pampa_unique_canonical": int(len(df_pampa)),
        "pampa_unique_connectivity": int(df_pampa["connectivity_smiles"].nunique()),
        "pampa_duplicate_rows_collapsed": int(n_dup_rows),
        "pampa_multi_entry_peptides": int(len(df_conflicts)),
        "pampa_high_conflict_sd_gt_05": int(n_high_conflict),
        "pampa_interlab_sd_mean_over_replicates": round(float(df_conflicts["sd_logp"].mean()), 4) if len(df_conflicts) else 0.0,
        "pampa_interlab_sd_median_over_replicates": round(float(df_conflicts["sd_logp"].median()), 4) if len(df_conflicts) else 0.0,
        "pampa_censored_le_neg8": n_cens_le8,
        "pampa_unmeasured_neg10": n_unmeas_10,
        "pampa_gt_neg4": n_gt_neg4,
        "pampa_mw_min": round(float(df_pampa["mw_calc"].min()), 2),
        "pampa_mw_max": round(float(df_pampa["mw_calc"].max()), 2),
        "pampa_heavy_atoms_max": int(df_pampa["heavy_atoms_calc"].max()),
        "r1_legacy": {
            "ks_test_size": len(ks_test_idx),
            "val_cal_size": len(val_cal),
            "train_core_size": len(train_core),
        },
        "r2_scaffold_ood": r2_stats,
        "r3_leave_source_out": {
            "n_unique_sources": int(n_unique_sources),
            "fold_sizes": r3_fold_sizes,
        },
        "r4_mmp_cliffs": {
            "total_same_source_mmps": int(len(mmp_df)),
            "activity_cliffs_ge_1log": int(mmp_df["is_activity_cliff"].sum()) if len(mmp_df) else 0,
            "stereoisomer_pairs": int(mmp_df["is_stereoisomer_pair"].sum()) if len(mmp_df) else 0,
            "stereoisomer_cliffs_ge_1log": int((mmp_df["is_stereoisomer_pair"] & mmp_df["is_activity_cliff"]).sum()) if len(mmp_df) else 0,
        },
    }
    (RES_DIR / "e1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Audit checksums of all generated outputs
    checksums = {"raw/" + raw_csv.name: raw_sha}
    for p in sorted(list(PROC_DIR.glob("*")) + list(RES_DIR.glob("*.json"))):
        if p.is_file():
            checksums[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256_file(p)
    (AUDIT_DIR / "e1_checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")

    # Generate programmatic Markdown report (zero hand-typed numbers!)
    top_conflicts_md = ""
    if len(df_conflicts):
        top5 = df_conflicts.head(5)
        lines_c = [
            "| Replicates | Sources | Min logP | Max logP | Range | SD | Latest logP |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for _, r in top5.iterrows():
            lines_c.append(
                f"| {int(r['n_replicates'])} | {r['sources'][:45]} | {r['min_logp']:.2f} | "
                f"{r['max_logp']:.2f} | {r['range_logp']:.2f} | {r['sd_logp']:.3f} | {r['latest_logp']:.2f} |"
            )
        top_conflicts_md = "\n".join(lines_c)

    report_md = f"""# Experiment E1 Results: Pre-Flight Data Hygiene & 4-Regime Benchmark Splits

**Generated Programmatically:** {summary['timestamp_utc']}  
**Raw Input:** `{summary['raw_file']}` (SHA-256: `{summary['raw_sha256'][:16]}...`)  
**Runtime:** {summary['elapsed_seconds']} s

## 1. Pre-Flight Data Hygiene & Assay Coverage
- **Raw rows loaded:** {summary['raw_rows']:,}
- **Valid RDKit canonical SMILES:** {summary['valid_smiles_rows']:,} (Failed: {summary['failed_smiles_rows']})
- **Multi-assay coverage:** {json.dumps(summary['assay_entry_counts'])}
- **PAMPA unique canonical SMILES:** {summary['pampa_unique_canonical']:,} (collapsed {summary['pampa_duplicate_rows_collapsed']:,} duplicate rows across {summary['pampa_multi_entry_peptides']:,} multi-entry peptides)
- **PAMPA unique connectivity (flat) SMILES:** {summary['pampa_unique_connectivity']:,} (revealing {summary['pampa_unique_canonical'] - summary['pampa_unique_connectivity']:,} stereoisomer variants)
- **MW range (programmatic RDKit):** {summary['pampa_mw_min']} – {summary['pampa_mw_max']} Da (max heavy atoms: {summary['pampa_heavy_atoms_max']})

## 2. Left-Censoring & Inter-Lab Noise Floor Audit
- **Left-censored ($\log P_{{\text{{PAMPA}}}} \le -8.0$):** {summary['pampa_censored_le_neg8']:,} ({100*summary['pampa_censored_le_neg8']/summary['pampa_unique_canonical']:.2f}%)
- **Unmeasured sentinel ($\log P_{{\text{{PAMPA}}}} = -10.0$):** {summary['pampa_unmeasured_neg10']:,} ({100*summary['pampa_unmeasured_neg10']/summary['pampa_unique_canonical']:.2f}%)
- **Upper tail ($\log P_{{\text{{PAMPA}}}} > -4.0$):** {summary['pampa_gt_neg4']:,}
- **Multi-entry replicate inter-lab SD:** Mean = **{summary['pampa_interlab_sd_mean_over_replicates']:.4f}**, Median = **{summary['pampa_interlab_sd_median_over_replicates']:.4f}** ({summary['pampa_high_conflict_sd_gt_05']} peptides exceed SD > 0.50)

### Top 5 Largest Inter-Lab Permeability Discrepancies
{top_conflicts_md}

## 3. Four-Regime Benchmark Split Verification
| Regime | Design | Partition Sizes / Counts | Key Verification Statistic |
| :--- | :--- | :--- | :--- |
| **R1 (Legacy)** | Kennard–Stone 5% test + `val_cal` + 10-fold CV | KS Test: {summary['r1_legacy']['ks_test_size']}, `val_cal`: {summary['r1_legacy']['val_cal_size']}, Core Train: {summary['r1_legacy']['train_core_size']} | Zero overlap asserted |
| **R2 (Scaffold OOD)** | Butina clustering (Tanimoto $\le 0.40$, 5-fold) | {summary['r2_scaffold_ood']['n_clusters']} clusters; folds: {summary['r2_scaffold_ood']['fold_sizes']} | Median train–test NN Tanimoto = **{summary['r2_scaffold_ood']['nn_tanimoto_median']:.3f}** |
| **R3 (Leave-Source-Out)** | 5-fold GroupKFold by literature `Source` | {summary['r3_leave_source_out']['n_unique_sources']} sources; folds: {summary['r3_leave_source_out']['fold_sizes']} | Zero publication leakage asserted |
| **R4 (Activity Cliffs & MMPs)** | Same-source pairs (Tanimoto $\ge 0.70$ or stereoisomer) | **{summary['r4_mmp_cliffs']['total_same_source_mmps']:,}** pairs | **{summary['r4_mmp_cliffs']['activity_cliffs_ge_1log']:,}** cliffs ($|\Delta\log P|\ge 1.0$); **{summary['r4_mmp_cliffs']['stereoisomer_pairs']:,}** stereoisomer pairs ({summary['r4_mmp_cliffs']['stereoisomer_cliffs_ge_1log']:,} stereoisomer cliffs) |
"""
    (RES_DIR / "E1_Hygiene_and_Benchmark_Report.md").write_text(report_md, encoding="utf-8")
    logger.info(f"=== EXPERIMENT E1 COMPLETED SUCCESSFULLY in {elapsed}s ===")


if __name__ == "__main__":
    main()
