#!/usr/bin/env python3
"""
Experiment E5 — Agent 3: Strictly Out-of-Fold Nested Meta-Stacking (CPU-Only).

1. Generates fast, strictly inside-fold OOF predictions for pretrained LM bases:
   - CLM_Ridge  (ChemBERTa-77M-MTR + ChemBERTa-77M-MLM, 768-dim)
   - ESM2_Ridge (ESM-2 35M, 480-dim)
   - DualLM_Ridge (ChemBERTa + PepCLM + ESM-2, 1248-dim; standalone benchmark)
2. Assembles the Level-1 base pool across Regimes R1, R2, and R3:
   - E2: RF_Chiral_PhysChem, XGB_Chiral_PhysChem, LGBM_Chiral_PhysChem
   - E4: ChameleonCyc_MP_MSE_mu, ChameleonCyc_MP_Full_mu, ChameleonCyc_MP_Full_sig
   - E5: CLM_Ridge, ESM2_Ridge
3. Trains strictly out-of-fold Level-2 Meta-Stackers (fit on fold_arr != f,
   predict on fold_arr == f; zero leakage; fresh scalers/models per fold):
   - Meta_Ridge    (RidgeCV on standardized 8-feature base pool)
   - Meta_NNLS     (scipy.optimize.nnls normalized convex stack on 7 point predictions)
   - Meta_Huber    (HuberRegressor on standardized 8-feature base pool)
   - Meta_SmallMLP (3-seed MLPRegressor(32, 16), alpha=0.5, early_stopping=True on 8-feature pool)
4. Evaluates R1, R2, R3 (all + conflict-excluded sensitivity) and R4 activity/stereoisomer cliffs.
5. Runs 2,000-replicate paired stratified bootstrap vs. E2 best & E4 Hybrid.
6. Saves outputs strictly to:
   - results/e5/agent3_meta_stacking.json
   - results/e5/agent3_oof.csv
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from e2_refine_r2_and_baselines import (  # noqa: E402
    compute_metrics,
    eval_r4_cliffs,
    paired_bootstrap_delta,
)

SEED = 42
N_BOOT = 2000

PROC_DIR = ROOT / "data" / "processed"
E2_DIR = ROOT / "results" / "e2"
E4_DIR = ROOT / "results" / "e4"
OUT_DIR = ROOT / "results" / "e5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REGIMES = [
    ("R1_10Fold_CV_Clamped", "r1_legacy_splits.json", "cv10_fold_ids"),
    ("R2_Hierarchical_OOD_Clamped", "r2_scaffold_ood_refined_splits.json", "fold_ids"),
    ("R3_Leave_Source_Out_Clamped", "r3_leave_source_out_splits.json", "fold_ids"),
]

E2_BASE_COLS = [
    "RF_Chiral_PhysChem",
    "XGB_Chiral_PhysChem",
    "LGBM_Chiral_PhysChem",
]
E2_ALL_COLS = ["RF_NonChiral_FP"] + E2_BASE_COLS

POINT_FEATURE_NAMES = [
    "E2_RF_Chiral",
    "E2_XGB_Chiral",
    "E2_LGBM_Chiral",
    "E4_ChameleonCyc_MSE",
    "E4_ChameleonCyc_Full",
    "E5_CLM_Ridge",
    "E5_ESM2_Ridge",
]
FULL_FEATURE_NAMES = POINT_FEATURE_NAMES + ["E4_ChameleonCyc_Full_sig"]


def fit_oof_ridge_lm(
    X: np.ndarray,
    y: np.ndarray,
    fold_arr: np.ndarray,
    alphas: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """Strictly inside-fold StandardScaler + exact fast GCV Ridge (via eigh on D x D Gram matrix)."""
    n = len(y)
    oof = np.zeros(n, dtype=np.float64)
    chosen_alphas: list[float] = []
    for f in sorted(int(v) for v in np.unique(fold_arr)):
        tr = np.where(fold_arr != f)[0]
        te = np.where(fold_arr == f)[0]
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_te = scaler.transform(X[te])
        y_tr = y[tr]
        y_mean = float(y_tr.mean())
        yc = y_tr - y_mean

        # Exact closed-form Ridge + efficient LOO-CV (GCV) via eigendecomposition of X^T X (D x D)
        # Since n_tr (~5500-6200) > D (480-1248), eigh on (D, D) is ~50x faster than full SVD!
        n_tr = len(tr)
        G = X_tr.T @ X_tr
        eigvals, V = np.linalg.eigh(G)
        eigvals = np.maximum(eigvals, 0.0)
        Xty = X_tr.T @ yc
        Vt_Xty = V.T @ Xty
        # Project X_tr onto eigenbasis once for exact LOO leverage (hat matrix diagonal)
        # H(alpha) = X V diag(1 / (eig + alpha)) V^T X^T; diag(H) = sum_k (XV)_ik^2 / (eig_k + alpha)
        XV = X_tr @ V
        XV_sq = XV * XV

        best_alpha = float(alphas[0])
        best_loo = np.inf
        best_w = None
        for a in alphas:
            inv_ea = 1.0 / (eigvals + a)
            w_a = V @ (inv_ea * Vt_Xty)
            resid = yc - X_tr @ w_a
            h_diag = XV_sq @ inv_ea + (1.0 / n_tr)
            denom = np.maximum(1.0 - h_diag, 1e-8)
            loo_mse = float(np.mean((resid / denom) ** 2))
            if loo_mse < best_loo:
                best_loo = loo_mse
                best_alpha = float(a)
                best_w = w_a

        oof[te] = y_mean + X_te @ best_w
        chosen_alphas.append(best_alpha)
    return oof, chosen_alphas


def summarize_fold_weights(
    weight_list: list[np.ndarray],
    feature_names: list[str],
    intercepts: list[float] | None = None,
) -> dict:
    """Mean +/- SD of learned Level-2 weights across outer folds + family totals."""
    W = np.vstack(weight_list)
    mean_w = W.mean(axis=0)
    sd_w = W.std(axis=0, ddof=0)
    per_feature = {
        name: {"mean": round(float(mean_w[i]), 5), "sd": round(float(sd_w[i]), 5)}
        for i, name in enumerate(feature_names)
    }
    family_map = {
        "E2_Trees_total": [i for i, n in enumerate(feature_names) if n.startswith("E2_")],
        "E4_ChameleonCyc_mu_total": [
            i for i, n in enumerate(feature_names) if n.startswith("E4_") and not n.endswith("_sig")
        ],
        "E5_CLM_total": [i for i, n in enumerate(feature_names) if n == "E5_CLM_Ridge"],
        "E5_ESM2_total": [i for i, n in enumerate(feature_names) if n == "E5_ESM2_Ridge"],
    }
    if "E4_ChameleonCyc_Full_sig" in feature_names:
        family_map["E4_Uncertainty_sig"] = [feature_names.index("E4_ChameleonCyc_Full_sig")]

    family_totals = {}
    for fam, idxs in family_map.items():
        if idxs:
            fam_vals = W[:, idxs].sum(axis=1)
            family_totals[fam] = {
                "mean": round(float(fam_vals.mean()), 5),
                "sd": round(float(fam_vals.std(ddof=0)), 5),
            }

    out = {"per_feature": per_feature, "family_totals": family_totals}
    if intercepts is not None:
        arr_b = np.asarray(intercepts, dtype=np.float64)
        out["intercept"] = {
            "mean": round(float(arr_b.mean()), 5),
            "sd": round(float(arr_b.std(ddof=0)), 5),
        }
    return out


def run_meta_stackers(
    Z_full: np.ndarray,
    Z_points: np.ndarray,
    y: np.ndarray,
    fold_arr: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Train strictly out-of-fold Level-2 meta-stackers across outer folds."""
    n = len(y)
    folds = sorted(int(v) for v in np.unique(fold_arr))

    oof_preds = {
        "Meta_Ridge": np.zeros(n, dtype=np.float64),
        "Meta_NNLS": np.zeros(n, dtype=np.float64),
        "Meta_Huber": np.zeros(n, dtype=np.float64),
        "Meta_SmallMLP": np.zeros(n, dtype=np.float64),
    }

    ridge_w_raw, ridge_w_std, ridge_b, ridge_alphas = [], [], [], []
    nnls_w_norm, nnls_w_raw = [], []
    huber_w_raw, huber_w_std, huber_b = [], [], []
    mlp_w_l2 = []

    ridge_grid = np.logspace(-3, 4, 29)

    for f in folds:
        tr = np.where(fold_arr != f)[0]
        te = np.where(fold_arr == f)[0]

        # Fresh scaler strictly inside outer training folds
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(Z_full[tr])
        X_te = scaler.transform(Z_full[te])
        y_tr = y[tr]

        # 1. Meta_Ridge (RidgeCV)
        m_ridge = RidgeCV(alphas=ridge_grid)
        m_ridge.fit(X_tr, y_tr)
        oof_preds["Meta_Ridge"][te] = m_ridge.predict(X_te)
        w_std = m_ridge.coef_.astype(np.float64)
        w_raw = w_std / np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0)
        b_raw = float(m_ridge.intercept_ - np.dot(w_raw, scaler.mean_))
        ridge_w_std.append(w_std)
        ridge_w_raw.append(w_raw)
        ridge_b.append(b_raw)
        ridge_alphas.append(float(m_ridge.alpha_))

        # 2. Meta_NNLS (normalized convex stack on the 7 point predictions)
        w_nnls_raw, _ = nnls(Z_points[tr], y_tr)
        w_sum = float(w_nnls_raw.sum())
        w_nnls = w_nnls_raw / w_sum if w_sum > 1e-12 else np.ones(Z_points.shape[1]) / Z_points.shape[1]
        oof_preds["Meta_NNLS"][te] = Z_points[te] @ w_nnls
        nnls_w_raw.append(w_nnls_raw.astype(np.float64))
        nnls_w_norm.append(w_nnls.astype(np.float64))

        # 3. Meta_Huber (HuberRegressor)
        m_huber = HuberRegressor(alpha=0.1, max_iter=500)
        m_huber.fit(X_tr, y_tr)
        oof_preds["Meta_Huber"][te] = m_huber.predict(X_te)
        hw_std = m_huber.coef_.astype(np.float64)
        hw_raw = hw_std / np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0)
        hb_raw = float(m_huber.intercept_ - np.dot(hw_raw, scaler.mean_))
        huber_w_std.append(hw_std)
        huber_w_raw.append(hw_raw)
        huber_b.append(hb_raw)

        # 4. Meta_SmallMLP (3-seed ensemble of MLPRegressor(32, 16), alpha=0.5, early_stopping=True)
        seed_preds = []
        seed_l2 = []
        for s in range(3):
            m_mlp = MLPRegressor(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                solver="adam",
                alpha=0.5,
                batch_size=128,
                learning_rate_init=1e-3,
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=15,
                random_state=SEED + f * 10 + s,
            )
            m_mlp.fit(X_tr, y_tr)
            seed_preds.append(m_mlp.predict(X_te))
            # Input-layer L2 norm share as feature importance proxy
            w0_norms = np.linalg.norm(m_mlp.coefs_[0], axis=1)
            seed_l2.append(w0_norms / max(float(w0_norms.sum()), 1e-12))
        oof_preds["Meta_SmallMLP"][te] = np.mean(seed_preds, axis=0)
        mlp_w_l2.append(np.mean(seed_l2, axis=0))

    weights_summary = {
        "Meta_Ridge": {
            "raw_scale_weights": summarize_fold_weights(ridge_w_raw, FULL_FEATURE_NAMES, ridge_b),
            "standardized_weights": summarize_fold_weights(ridge_w_std, FULL_FEATURE_NAMES),
            "chosen_alphas": ridge_alphas,
        },
        "Meta_NNLS": {
            "normalized_convex_weights": summarize_fold_weights(nnls_w_norm, POINT_FEATURE_NAMES),
            "raw_unconstrained_weights": summarize_fold_weights(nnls_w_raw, POINT_FEATURE_NAMES),
        },
        "Meta_Huber": {
            "raw_scale_weights": summarize_fold_weights(huber_w_raw, FULL_FEATURE_NAMES, huber_b),
            "standardized_weights": summarize_fold_weights(huber_w_std, FULL_FEATURE_NAMES),
        },
        "Meta_SmallMLP": {
            "input_layer_l2_share": summarize_fold_weights(mlp_w_l2, FULL_FEATURE_NAMES),
        },
    }
    return oof_preds, weights_summary


def main() -> None:
    t0 = time.time()
    print("=== E5 Agent 3: Nested Meta-Stacking (CPU-Only, Zero Leakage) ===", flush=True)

    # Load canonical table & cached OOF predictions
    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    e2_oof = pd.read_csv(E2_DIR / "e2_oof_predictions.csv")
    e4_oof = pd.read_csv(E4_DIR / "e4_oof_predictions.csv")

    assert (df["CycPeptMPDB_ID"].to_numpy() == e2_oof["CycPeptMPDB_ID"].to_numpy()).all(), "E2 ID mismatch!"
    assert (df["CycPeptMPDB_ID"].to_numpy() == e4_oof["CycPeptMPDB_ID"].to_numpy()).all(), "E4 ID mismatch!"

    n = len(df)
    y_raw = df["logp_pampa"].to_numpy(dtype=np.float64)
    y_clamped = np.clip(y_raw, -8.0, -4.0)
    assert np.allclose(y_clamped, e2_oof["y_clamped"].to_numpy(dtype=np.float64)), "y_clamped mismatch!"
    low_conflict_mask = df["is_low_conflict"].to_numpy(dtype=bool)

    # Load cached pretrained LM embeddings
    npz = np.load(PROC_DIR / "e5_pretrained_lm_embeddings.npz", allow_pickle=True)
    X_chemberta = npz["chemberta"].astype(np.float64)
    X_pepclm = npz["pepclm"].astype(np.float64)
    X_esm2 = npz["esm2"].astype(np.float64)
    X_clm = np.hstack([X_chemberta, X_pepclm])  # 768-dim
    X_duallm = np.hstack([X_chemberta, X_pepclm, X_esm2])  # 1248-dim
    assert X_clm.shape == (n, 768) and X_esm2.shape == (n, 480)
    print(f"Loaded N={n} molecules | CLM={X_clm.shape}, ESM2={X_esm2.shape}, DualLM={X_duallm.shape}", flush=True)

    # Load R4 MMP table (needed columns only for speed & low RAM)
    mmp_df = pd.read_csv(
        PROC_DIR / "r4_activity_cliffs_mmp.csv",
        usecols=["idx_i", "idx_j", "is_stereoisomer_pair", "is_activity_cliff"],
    )
    print(f"Loaded R4 MMP pairs: {len(mmp_df):,}", flush=True)

    lm_alpha_grid = np.logspace(-1, 5, 25)

    results: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "agent": "Agent_3_Nested_Meta_Stacking",
        "device": "CPU_only",
        "n_molecules": int(n),
        "n_boot": N_BOOT,
        "seed": SEED,
        "level1_point_features": POINT_FEATURE_NAMES,
        "level1_full_features": FULL_FEATURE_NAMES,
        "regimes": {},
        "learned_meta_weights": {},
        "bootstrap_vs_E2_best": {},
        "bootstrap_vs_E4_hybrid": {},
        "r4_cliffs": {},
    }

    oof_export = pd.DataFrame(
        {
            "CycPeptMPDB_ID": df["CycPeptMPDB_ID"].to_numpy(),
            "y_clamped": y_clamped,
        }
    )

    for reg_name, split_file, split_key in REGIMES:
        t_reg = time.time()
        split_obj = json.loads((PROC_DIR / split_file).read_text(encoding="utf-8"))
        fold_arr = np.asarray(split_obj[split_key], dtype=int)
        assert len(fold_arr) == n
        print(f"\n--- Regime: {reg_name} ({len(np.unique(fold_arr))} folds) ---", flush=True)

        # 1. Fast inside-fold OOF base predictions for pretrained LMs
        clm_oof, clm_alphas = fit_oof_ridge_lm(X_clm, y_clamped, fold_arr, lm_alpha_grid)
        esm2_oof, esm2_alphas = fit_oof_ridge_lm(X_esm2, y_clamped, fold_arr, lm_alpha_grid)
        duallm_oof, duallm_alphas = fit_oof_ridge_lm(X_duallm, y_clamped, fold_arr, lm_alpha_grid)
        print(f"  [Step 1] LM Ridge OOF done ({time.time()-t_reg:.1f}s)", flush=True)

        # 2. Assemble Level-1 base pool
        e2_rf = e2_oof[f"{reg_name}__RF_Chiral_PhysChem"].to_numpy(dtype=np.float64)
        e2_xgb = e2_oof[f"{reg_name}__XGB_Chiral_PhysChem"].to_numpy(dtype=np.float64)
        e2_lgbm = e2_oof[f"{reg_name}__LGBM_Chiral_PhysChem"].to_numpy(dtype=np.float64)
        e4_mse = e4_oof[f"{reg_name}__ChameleonCyc_MP_MSE_mu"].to_numpy(dtype=np.float64)
        e4_full = e4_oof[f"{reg_name}__ChameleonCyc_MP_Full_mu"].to_numpy(dtype=np.float64)
        e4_sig = e4_oof[f"{reg_name}__ChameleonCyc_MP_Full_sig"].to_numpy(dtype=np.float64)
        e4_hybrid = e4_oof[f"{reg_name}__Hybrid_ChameleonCyc_GBDT"].to_numpy(dtype=np.float64)

        Z_points = np.column_stack([e2_rf, e2_xgb, e2_lgbm, e4_mse, e4_full, clm_oof, esm2_oof])
        Z_full = np.column_stack([Z_points, e4_sig])

        # 3. Strictly out-of-fold Level-2 Meta-Stackers
        meta_oofs, meta_weights = run_meta_stackers(Z_full, Z_points, y_clamped, fold_arr)
        print(f"  [Step 2] Level-2 Meta-Stackers done ({time.time()-t_reg:.1f}s)", flush=True)
        results["learned_meta_weights"][reg_name] = meta_weights

        # Identify best E2 baseline by RMSE in this regime
        e2_candidates = {
            c: e2_oof[f"{reg_name}__{c}"].to_numpy(dtype=np.float64) for c in E2_ALL_COLS
        }
        e2_best_name = min(
            e2_candidates.keys(),
            key=lambda k: compute_metrics(y_clamped, e2_candidates[k])["RMSE"],
        )
        e2_best_pred = e2_candidates[e2_best_name]

        # Collect all models to evaluate and log
        eval_models = {
            f"Ref_E2_Best ({e2_best_name})": e2_best_pred,
            "Ref_E4_ChameleonCyc_MP_Full": e4_full,
            "Ref_E4_Hybrid_ChameleonCyc_GBDT": e4_hybrid,
            "E5_CLM_Ridge": clm_oof,
            "E5_ESM2_Ridge": esm2_oof,
            "E5_DualLM_Ridge": duallm_oof,
            "Meta_Ridge": meta_oofs["Meta_Ridge"],
            "Meta_NNLS": meta_oofs["Meta_NNLS"],
            "Meta_Huber": meta_oofs["Meta_Huber"],
            "Meta_SmallMLP": meta_oofs["Meta_SmallMLP"],
        }

        results["regimes"][reg_name] = {
            "e2_best_model": e2_best_name,
            "lm_ridge_alphas": {
                "CLM_Ridge": clm_alphas,
                "ESM2_Ridge": esm2_alphas,
                "DualLM_Ridge": duallm_alphas,
            },
            "metrics": {},
        }
        results["r4_cliffs"][reg_name] = {}

        for mname, pred in eval_models.items():
            m_all = compute_metrics(y_clamped, pred)
            m_lc = compute_metrics(y_clamped[low_conflict_mask], pred[low_conflict_mask])
            results["regimes"][reg_name]["metrics"][mname] = {
                "all": m_all,
                "conflict_excluded_sd_le_05": m_lc,
            }
            r4_st = eval_r4_cliffs(mmp_df, y_clamped, pred)
            results["r4_cliffs"][reg_name][mname] = r4_st
            print(
                f"  {mname:34s} | MAE={m_all['MAE']:.4f} RMSE={m_all['RMSE']:.4f} "
                f"R2={m_all['R2']:.4f} rho={m_all['Spearman']:.4f} | "
                f"R4 Cliff={r4_st['activity_cliffs_ge1']['dir_acc_pct']:.2f}% "
                f"Stereo={r4_st['stereoisomer_cliffs_ge1']['dir_acc_pct']:.2f}%",
                flush=True,
            )

        # Save E5 + Meta OOF columns
        for col_name, arr in [
            ("CLM_Ridge", clm_oof),
            ("ESM2_Ridge", esm2_oof),
            ("DualLM_Ridge", duallm_oof),
            ("Meta_Ridge", meta_oofs["Meta_Ridge"]),
            ("Meta_NNLS", meta_oofs["Meta_NNLS"]),
            ("Meta_Huber", meta_oofs["Meta_Huber"]),
            ("Meta_SmallMLP", meta_oofs["Meta_SmallMLP"]),
        ]:
            oof_export[f"{reg_name}__{col_name}"] = np.round(arr, 5)

        # 4. 2,000-replicate paired stratified bootstrap vs E2 best & E4 Hybrid
        results["bootstrap_vs_E2_best"][reg_name] = {"baseline": e2_best_name}
        results["bootstrap_vs_E4_hybrid"][reg_name] = {"baseline": "Hybrid_ChameleonCyc_GBDT"}
        for mname in ["Meta_Ridge", "Meta_NNLS", "Meta_Huber", "Meta_SmallMLP"]:
            results["bootstrap_vs_E2_best"][reg_name][mname] = paired_bootstrap_delta(
                y_clamped, meta_oofs[mname], e2_best_pred, n_boot=N_BOOT, seed=SEED
            )
            results["bootstrap_vs_E4_hybrid"][reg_name][mname] = paired_bootstrap_delta(
                y_clamped, meta_oofs[mname], e4_hybrid, n_boot=N_BOOT, seed=SEED
            )

        # Print NNLS family weights for quick console check
        fam_nnls = meta_weights["Meta_NNLS"]["normalized_convex_weights"]["family_totals"]
        print(
            f"  [NNLS Weights] E2={fam_nnls['E2_Trees_total']['mean']:.3f}, "
            f"E4={fam_nnls['E4_ChameleonCyc_mu_total']['mean']:.3f}, "
            f"CLM={fam_nnls['E5_CLM_total']['mean']:.3f}, "
            f"ESM2={fam_nnls['E5_ESM2_total']['mean']:.3f} ({time.time()-t_reg:.1f}s)",
            flush=True,
        )

    elapsed = round(time.time() - t0, 2)
    results["elapsed_seconds"] = elapsed

    # Save strictly to results/e5/agent3_meta_stacking.json and results/e5/agent3_oof.csv
    (OUT_DIR / "agent3_meta_stacking.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    oof_export.to_csv(OUT_DIR / "agent3_oof.csv", index=False)
    print(f"\n=== Completed in {elapsed}s ===", flush=True)
    print(f"Saved: {OUT_DIR / 'agent3_meta_stacking.json'}", flush=True)
    print(f"Saved: {OUT_DIR / 'agent3_oof.csv'}", flush=True)


if __name__ == "__main__":
    main()
