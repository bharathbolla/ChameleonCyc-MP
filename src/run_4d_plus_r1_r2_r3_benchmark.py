#!/usr/bin/env python3
"""
Evaluates our 42 newly mined Water/Hexane MD trajectory features (CycPeptMPDB-4D-Plus:
IMHBs, amide burial, backbone torsion flexibility across 1.032M frames) combined with
Chiral 2D and Top-K SAE across ALL THREE PAMPA regimes (R1 10-Fold CV, R2 Scaffold OOD,
and R3 Leave-Source-Out) on the matched N=5,135 4D cohort (clamped [-8, -4] scale).

Outputs:
  CycPep Modeling/results/rev_experiments/rev4_4d_plus_r1_r2_r3.json
"""

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from build_explorer_bundle import featurize_smiles

DATA_CSV = ROOT / "data" / "processed" / "pampa_canonical_audited.csv"
FOURD_CSV = ROOT / "CycPep_4D_NextGen" / "results" / "CycPeptMPDB_4D_Plus_features.csv"
EMB_NPZ = ROOT / "data" / "processed" / "e5_pretrained_lm_embeddings.npz"
R1_JSON = ROOT / "data" / "processed" / "r1_legacy_splits.json"
R2_JSON = ROOT / "data" / "processed" / "r2_scaffold_ood_refined_splits.json"
R3_JSON = ROOT / "data" / "processed" / "r3_leave_source_out_splits.json"
OUT_JSON = ROOT / "results" / "rev_experiments" / "rev4_4d_plus_r1_r2_r3.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def extract_folds(split_obj, n_total):
    """Extract list of (train_idx, test_idx) from our canonical split JSONs."""
    for arr_key in ("cv10_fold_ids", "fold_ids", "r2_fold_ids", "r3_fold_ids"):
        if arr_key in split_obj:
            fids = np.array(split_obj[arr_key], dtype=int)
            out = []
            for fid in sorted(np.unique(fids)):
                te = np.where(fids == fid)[0]
                tr = np.where(fids != fid)[0]
                out.append((tr, te))
            return out
    if "folds" in split_obj and isinstance(split_obj["folds"], list):
        return [(np.array(f["train_idx"], dtype=int), np.array(f["test_idx"], dtype=int)) for f in split_obj["folds"]]
    raise KeyError(f"Unknown split keys: {list(split_obj.keys())}")


def eval_regime(X_dict, y, valid_mask, folds, seed=42):
    """Evaluate all feature sets strictly on valid_mask (N=5,135 4D cohort) with zero leakage."""
    res = {}
    for name, X in X_dict.items():
        oof = np.full(len(y), np.nan, dtype=np.float64)
        for tr_all, te_all in folds:
            tr = tr_all[valid_mask[tr_all]]
            te = te_all[valid_mask[te_all]]
            if len(te) == 0 or len(tr) < 50:
                continue
            model = lgb.LGBMRegressor(
                n_estimators=400, learning_rate=0.05, num_leaves=47,
                colsample_bytree=0.55, subsample=0.85, reg_alpha=0.2, reg_lambda=1.5,
                random_state=seed, n_jobs=-1, verbose=-1,
            )
            model.fit(X[tr], y[tr])
            oof[te] = model.predict(X[te])
        m = valid_mask & (~np.isnan(oof))
        yt, yp = y[m], oof[m]
        res[name] = {
            "n": int(m.sum()),
            "R2": float(r2_score(yt, yp)),
            "MAE": float(mean_absolute_error(yt, yp)),
            "RMSE": float(root_mean_squared_error(yt, yp)),
            "Spearman": float(spearmanr(yt, yp).statistic),
        }
    return res


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_CSV)
    y = np.clip(df["logp_pampa"].to_numpy(dtype=np.float32), -8.0, -4.0)

    # Load 4D-Plus features and align by CycPeptMPDB_ID
    df4 = pd.read_csv(FOURD_CSV)
    id_col4 = "CycPeptMPDB_ID" if "CycPeptMPDB_ID" in df4.columns else df4.columns[0]
    feat_cols4 = [c for c in df4.select_dtypes(include=[np.number]).columns if c not in (id_col4, "PAMPA", "logp_pampa")]
    df4_num = df4[[id_col4] + feat_cols4].drop_duplicates(subset=[id_col4])
    merged = df[["CycPeptMPDB_ID"]].merge(df4_num, left_on="CycPeptMPDB_ID", right_on=id_col4, how="left")
    X_4d = merged[feat_cols4].to_numpy(dtype=np.float32)
    valid_mask = ~np.isnan(X_4d).any(axis=1)
    X_4d_clean = np.nan_to_num(X_4d, nan=0.0)
    print(f"Matched 4D-Plus cohort: {int(valid_mask.sum()):,} / {len(df):,} peptides | {len(feat_cols4)} 4D-Plus features")

    # Featurize Chiral 2D (2,048 FP + 26 RDKit descriptors)
    fps, descs = [], []
    for smi in df["canonical_smiles"]:
        fp, d = featurize_smiles(smi)
        fps.append(fp); descs.append(d)
    X_2d = np.hstack([np.vstack(fps), np.vstack(descs)])

    # Load Top-32 Sparse SAE switches from saved app bundle (deterministic)
    import joblib
    bundle = joblib.load(ROOT / "app" / "chameleoncyc_model_bundle.joblib")
    X_sae = bundle["X_sae"]

    X_dict = {
        "Chiral_2D": X_2d,
        "Chiral_2D_plus_SAE32": np.hstack([X_2d, X_sae]),
        "Chiral_2D_plus_4DPlus": np.hstack([X_2d, X_4d_clean]),
        "Chiral_2D_plus_SAE32_plus_4DPlus": np.hstack([X_2d, X_sae, X_4d_clean]),
    }

    r1_folds = extract_folds(json.loads(R1_JSON.read_text()), len(df))
    r2_folds = extract_folds(json.loads(R2_JSON.read_text()), len(df))
    r3_folds = extract_folds(json.loads(R3_JSON.read_text()), len(df))

    out = {
        "n_4d_cohort": int(valid_mask.sum()),
        "n_4d_plus_features": int(len(feat_cols4)),
        "regimes": {
            "R1_10Fold_CV_Clamped": eval_regime(X_dict, y, valid_mask, r1_folds),
            "R2_Hierarchical_OOD_Clamped": eval_regime(X_dict, y, valid_mask, r2_folds),
            "R3_Leave_Source_Out_Clamped": eval_regime(X_dict, y, valid_mask, r3_folds),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved 4D-Plus R1/R2/R3 benchmark -> {OUT_JSON} ({out['elapsed_sec']}s)")
    for reg, m in out["regimes"].items():
        print(f"\n=== {reg} ===")
        for k, v in m.items():
            print(f"  {k:34s}: R2={v['R2']:+.4f} | MAE={v['MAE']:.4f} | RMSE={v['RMSE']:.4f} | rho={v['Spearman']:.4f}")


if __name__ == "__main__":
    main()
