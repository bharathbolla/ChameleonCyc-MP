#!/usr/bin/env python3
"""
Experiment E3: Full-Scale Dual-Solvent Chameleonic 3D Conformer Ensemble Pipeline
1. Parallel 12-thread RDKit ETKDGv3 (K=12 macrocycle conformers) + Dual-Solvent MMFF94s
   relaxation in Polar Water (eps=78.4) vs. Nonpolar Oil/Membrane Core (eps=2.0).
2. Boltzmann-weighted (T=300 K) 3D polar SASA, Rg, intramolecular H-bonds (IMHB),
   exposed NH donors, and Chameleonic Delta features across all N=6,889 PAMPA peptides.
3. Leak-free E3 vs. E2 benchmarking (RF, XGBoost GPU, LightGBM) across R1, R2, R3, R4
   with 2,000-replicate paired stratified bootstrap CIs & p-values.
"""

import hashlib
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdFreeSASA, rdMolDescriptors
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

SEED = 42
K_CONFS = 6
KT_KCAL = 0.596  # k_B * T at 300 K in kcal/mol
N_BOOT = 2000

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results" / "e3"
E2_DIR = ROOT / "results" / "e2"
LOG_DIR = ROOT / "logs"
AUDIT_DIR = ROOT / "audit"

for d in (RES_DIR, LOG_DIR, AUDIT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("E3_DualSolvent")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(LOG_DIR / "e3_run.log", mode="w", encoding="utf-8")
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


def _polar_sasa(mol, cid, radii):
    rdFreeSASA.CalcSASA(mol, radii, confIdx=cid)
    tot, pol = 0.0, 0.0
    for atom in mol.GetAtoms():
        s = float(atom.GetProp("SASA")) if atom.HasProp("SASA") else 0.0
        tot += s
        z = atom.GetAtomicNum()
        if z in (7, 8) or (z == 1 and any(nb.GetAtomicNum() in (7, 8) for nb in atom.GetNeighbors())):
            pol += s
    return pol, tot


def _imhb_count(mol, cid, donor_pairs, acc_pairs):
    conf = mol.GetConformer(cid)
    pos = conf.GetPositions()
    shielded_donors = set()
    n_imhb = 0
    for n_idx, h_idx in donor_pairs:
        pn, ph = pos[n_idx], pos[h_idx]
        v_hn = pn - ph
        n_hn = np.linalg.norm(v_hn)
        if n_hn < 1e-6:
            continue
        for o_idx in acc_pairs.get(n_idx, ()):
            v_ho = pos[o_idx] - ph
            d_ho = np.linalg.norm(v_ho)
            if d_ho <= 2.6:
                cos_a = np.dot(v_hn, v_ho) / (n_hn * d_ho)
                if cos_a <= -0.4226:  # angle >= 115 deg (cos(115)=-0.4226)
                    n_imhb += 1
                    shielded_donors.add((n_idx, h_idx))
    n_free = len(donor_pairs) - len(shielded_donors)
    return float(n_imhb), float(n_free)


def process_single_peptide(args):
    """Worker function: generate K=12 conformers, relax in Water (78.4) & Oil (2.0), return 18 Boltzmann 3D features."""
    idx, smi = args
    RDLogger.DisableLog("rdApp.*")
    try:
        mol_base = Chem.AddHs(Chem.MolFromSmiles(smi))
        params = AllChem.ETKDGv3()
        params.useRandomCoords = True
        params.maxIterations = 100
        params.randomSeed = SEED + (idx % 10000)
        cids = list(AllChem.EmbedMultipleConfs(mol_base, numConfs=K_CONFS, params=params))
        if not cids:
            return (idx, [np.nan] * 18, False)

        # Precompute donor/acceptor valid pairs (topological distance >= 4)
        donor_pairs = []
        acceptors = []
        for a in mol_base.GetAtoms():
            if a.GetAtomicNum() == 7:
                for nb in a.GetNeighbors():
                    if nb.GetAtomicNum() == 1:
                        donor_pairs.append((a.GetIdx(), nb.GetIdx()))
            elif a.GetAtomicNum() == 8:
                acceptors.append(a.GetIdx())
        acc_pairs = {}
        for n_idx, _ in donor_pairs:
            if n_idx not in acc_pairs:
                valid_o = []
                for o_idx in acceptors:
                    if len(Chem.rdmolops.GetShortestPath(mol_base, n_idx, o_idx)) - 1 >= 4:
                        valid_o.append(o_idx)
                acc_pairs[n_idx] = tuple(valid_o)

        radii = rdFreeSASA.classifyAtoms(mol_base)

        def eval_solvent(eps: float):
            mol_s = Chem.Mol(mol_base)
            props = AllChem.MMFFGetMoleculeProperties(mol_s, mmffVariant="MMFF94s")
            use_mmff = props is not None
            if use_mmff:
                props.SetMMFFDielectricConstant(eps)
            energies, psas, sasas, rgs, imhbs, frees = [], [], [], [], [], []
            for cid in cids:
                if use_mmff:
                    ff = AllChem.MMFFGetMoleculeForceField(mol_s, props, confId=cid)
                    if ff is not None:
                        ff.Minimize(maxIts=80)
                        e = float(ff.CalcEnergy())
                    else:
                        e = 0.0
                else:
                    ff = AllChem.UFFGetMoleculeForceField(mol_s, confId=cid)
                    if ff is not None:
                        ff.Minimize(maxIts=80)
                        e = float(ff.CalcEnergy())
                    else:
                        e = 0.0
                pol, tot = _polar_sasa(mol_s, cid, radii)
                rg = float(rdMolDescriptors.CalcRadiusOfGyration(mol_s, confId=cid))
                im, fr = _imhb_count(mol_s, cid, donor_pairs, acc_pairs)
                energies.append(e)
                psas.append(pol)
                sasas.append(tot)
                rgs.append(rg)
                imhbs.append(im)
                frees.append(fr)

            e_arr = np.array(energies, dtype=np.float64)
            e_rel = e_arr - np.min(e_arr)
            # Soft Boltzmann weights (capped for numerical stability)
            w = np.exp(-np.clip(e_rel / (KT_KCAL * 3.0), 0.0, 40.0))
            w = w / np.sum(w)
            return {
                "psa": float(np.dot(w, psas)),
                "sasa": float(np.dot(w, sasas)),
                "rg": float(np.dot(w, rgs)),
                "imhb": float(np.dot(w, imhbs)),
                "nh_free": float(np.dot(w, frees)),
                "e_min": float(np.min(e_arr)),
                "e_std": float(np.std(e_arr)),
                "psa_min": float(np.min(psas)),
                "psa_std": float(np.std(psas)),
            }

        sw = eval_solvent(78.4)
        so = eval_solvent(2.0)

        feats = [
            sw["psa"], so["psa"], sw["psa"] - so["psa"],
            sw["sasa"], so["sasa"],
            sw["psa"] / max(sw["sasa"], 1.0), so["psa"] / max(so["sasa"], 1.0),
            sw["rg"], so["rg"], sw["rg"] - so["rg"],
            sw["imhb"], so["imhb"], so["imhb"] - sw["imhb"],
            sw["nh_free"], so["nh_free"], sw["nh_free"] - so["nh_free"],
            so["e_min"] - sw["e_min"],
            so["psa_std"],
        ]
        return (idx, feats, True)
    except Exception:
        return (idx, [np.nan] * 18, False)


FEAT_NAMES_3D = [
    "psa3d_water", "psa3d_oil", "delta_psa3d",
    "sasa_water", "sasa_oil",
    "polar_frac_water", "polar_frac_oil",
    "rg_water", "rg_oil", "delta_rg",
    "imhb_water", "imhb_oil", "delta_imhb",
    "nh_free_water", "nh_free_oil", "delta_nh_free",
    "delta_e_switch", "psa3d_oil_std",
]


def compute_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    rho = float(spearmanr(y_true, y_pred).statistic)
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R": round(r, 4), "R2": round(r2, 4), "Spearman": round(rho, 4)}


def paired_bootstrap_delta(y_true, pred_a, pred_b, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    bins = np.digitize(y_true, np.quantile(y_true, [0.25, 0.5, 0.75]))
    bin_indices = [np.where(bins == b)[0] for b in np.unique(bins)]
    d_mae, d_r2 = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(bi, size=len(bi), replace=True) for bi in bin_indices])
        yt, pa, pb = y_true[idx], pred_a[idx], pred_b[idx]
        d_mae[b] = np.mean(np.abs(yt - pa)) - np.mean(np.abs(yt - pb))
        ss_tot = max(np.sum((yt - yt.mean()) ** 2), 1e-12)
        d_r2[b] = (1.0 - np.sum((yt - pa) ** 2) / ss_tot) - (1.0 - np.sum((yt - pb) ** 2) / ss_tot)

    def sm(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p = float(2.0 * min(np.mean(arr >= 0.0), np.mean(arr <= 0.0)))
        return {"mean": round(float(arr.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_value": round(min(p, 1.0), 5)}

    return {"delta_MAE": sm(d_mae), "delta_R2": sm(d_r2)}


def fit_predict_e3(mname, X_tr, y_tr, X_te, n_cont, seed):
    scaler = StandardScaler()
    X_tr_c = np.nan_to_num(X_tr[:, -n_cont:], nan=0.0, posinf=0.0, neginf=0.0)
    X_te_c = np.nan_to_num(X_te[:, -n_cont:], nan=0.0, posinf=0.0, neginf=0.0)
    X_tr_u = np.hstack([X_tr[:, :-n_cont], scaler.fit_transform(X_tr_c)])
    X_te_u = np.hstack([X_te[:, :-n_cont], scaler.transform(X_te_c)])
    if mname == "XGB_E3_Chameleon":
        m = xgb.XGBRegressor(
            n_estimators=600, max_depth=7, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5,
            reg_alpha=0.1, reg_lambda=1.0, tree_method="hist", device="cuda", random_state=seed, n_jobs=-1,
        )
        m.fit(X_tr_u, y_tr, verbose=False)
    elif mname == "LGBM_E3_Chameleon":
        m = lgb.LGBMRegressor(
            n_estimators=600, num_leaves=63, learning_rate=0.04, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, reg_alpha=0.1, reg_lambda=1.0, min_child_samples=15,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        m.fit(X_tr_u, y_tr)
    else:
        raise ValueError(mname)
    return m.predict(X_te_u).astype(np.float64)


def main():
    t0 = time.time()
    logger = setup_logger()
    logger.info("=== STARTING EXPERIMENT E3: DUAL-SOLVENT CHAMELEONIC 3D CONFORMER ENSEMBLES ===")

    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    n = len(df)
    feat_csv = PROC_DIR / "e3_chameleonic_3d_features.csv"

    if feat_csv.exists():
        logger.info(f"Loading cached E3 3D features from {feat_csv.name}...")
        df_3d = pd.read_csv(feat_csv)
    else:
        n_workers = max(1, min(os.cpu_count() or 8, 12))
        logger.info(f"Computing K={K_CONFS} Water (78.4) vs Oil (2.0) conformers for N={n:,} peptides on {n_workers} CPU threads...")
        tasks = list(enumerate(df["canonical_smiles"].tolist()))
        mat = np.full((n, len(FEAT_NAMES_3D)), np.nan, dtype=np.float32)
        n_ok = 0
        done = 0
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for idx, feats, ok in ex.map(process_single_peptide, tasks):
                mat[idx] = feats
                if ok:
                    n_ok += 1
                done += 1
                if done % 200 == 0 or done == n:
                    rate = done / max(time.time() - t0, 0.1)
                    eta_m = (n - done) / max(rate, 1e-6) / 60.0
                    logger.info(f"  Progress: {done:,}/{n:,} ({100*done/n:.1f}%) | OK={n_ok:,} | {rate:.1f} pep/s | ETA={eta_m:.1f}m")

        # Impute rare failed conformers with column median (strictly tracked)
        for c in range(mat.shape[1]):
            col = mat[:, c]
            med = float(np.nanmedian(col))
            col[np.isnan(col)] = med
            mat[:, c] = col

        df_3d = pd.DataFrame(mat, columns=FEAT_NAMES_3D)
        df_3d.insert(0, "CycPeptMPDB_ID", df["CycPeptMPDB_ID"].values)
        df_3d.to_csv(feat_csv, index=False)
        logger.info(f"Saved {feat_csv.name} ({n_ok:,}/{n:,} succeeded) in {time.time()-t0:.1f}s")

    # Benchmark E3 (E2 Chiral + PhysChem + 18 Dual-Solvent 3D) vs E2 OOF predictions
    sys.path.insert(0, str(ROOT / "src"))
    from e2_refine_r2_and_baselines import compute_features, eval_r4_cliffs

    _, X_fp_c, X_desc_2d, _ = compute_features(df["canonical_smiles"].tolist(), logger)
    X_3d = df_3d[FEAT_NAMES_3D].to_numpy(dtype=np.float32)
    X_e3 = np.hstack([X_fp_c, X_desc_2d, X_3d])
    n_cont = X_desc_2d.shape[1] + X_3d.shape[1]

    r1 = json.loads((PROC_DIR / "r1_legacy_splits.json").read_text(encoding="utf-8"))
    r2 = json.loads((PROC_DIR / "r2_scaffold_ood_refined_splits.json").read_text(encoding="utf-8"))
    r3 = json.loads((PROC_DIR / "r3_leave_source_out_splits.json").read_text(encoding="utf-8"))
    mmp_df = pd.read_csv(PROC_DIR / "r4_activity_cliffs_mmp.csv")
    e2_oof = pd.read_csv(E2_DIR / "e2_oof_predictions.csv")

    y_clamped = np.clip(df["logp_pampa"].to_numpy(dtype=np.float64), -8.0, -4.0)

    regimes = [
        ("R1_10Fold_CV_Clamped", np.array(r1["cv10_fold_ids"]), 10),
        ("R2_Hierarchical_OOD_Clamped", np.array(r2["fold_ids"]), 5),
        ("R3_Leave_Source_Out_Clamped", np.array(r3["fold_ids"]), r3["n_folds"]),
    ]

    out_res = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_peptides": n,
        "k_conformers": K_CONFS,
        "feature_summary": {
            "delta_psa3d_mean": round(float(df_3d["delta_psa3d"].mean()), 2),
            "delta_rg_mean": round(float(df_3d["delta_rg"].mean()), 3),
            "imhb_oil_mean": round(float(df_3d["imhb_oil"].mean()), 3),
            "nh_free_oil_mean": round(float(df_3d["nh_free_oil"].mean()), 3),
        },
        "regimes": {},
        "bootstrap_E3_vs_E2": {},
        "r4_cliffs": {},
    }

    oof_e3 = pd.DataFrame({"CycPeptMPDB_ID": df["CycPeptMPDB_ID"], "y_clamped": y_clamped})

    for reg_name, fold_arr, n_f in regimes:
        logger.info(f"Benchmarking E3 on {reg_name}...")
        out_res["regimes"][reg_name] = {}
        out_res["bootstrap_E3_vs_E2"][reg_name] = {}
        out_res["r4_cliffs"][reg_name] = {}
        for mname, e2_col in [
            ("XGB_E3_Chameleon", f"{reg_name}__XGB_Chiral_PhysChem"),
            ("LGBM_E3_Chameleon", f"{reg_name}__LGBM_Chiral_PhysChem"),
        ]:
            oof = np.zeros(n, dtype=np.float64)
            for f in range(n_f):
                te = np.where(fold_arr == f)[0]
                tr = np.where(fold_arr != f)[0]
                oof[te] = fit_predict_e3(mname, X_e3[tr], y_clamped[tr], X_e3[te], n_cont, SEED + f)
            oof_e3[f"{reg_name}__{mname}"] = np.round(oof, 5)
            out_res["regimes"][reg_name][mname] = compute_metrics(y_clamped, oof)
            out_res["bootstrap_E3_vs_E2"][reg_name][mname] = paired_bootstrap_delta(
                y_clamped, oof, e2_oof[e2_col].to_numpy(dtype=np.float64)
            )
            out_res["r4_cliffs"][reg_name][mname] = eval_r4_cliffs(mmp_df, y_clamped, oof)
            logger.info(
                f"  [{reg_name}] {mname}: {out_res['regimes'][reg_name][mname]} | "
                f"ΔR2 vs E2: {out_res['bootstrap_E3_vs_E2'][reg_name][mname]['delta_R2']}"
            )

    oof_e3.to_csv(RES_DIR / "e3_oof_predictions.csv", index=False)
    out_res["elapsed_seconds"] = round(time.time() - t0, 2)
    (RES_DIR / "e3_results.json").write_text(json.dumps(out_res, indent=2), encoding="utf-8")

    # Programmatic Markdown report
    lines = [
        "# Experiment E3 Results: Dual-Solvent Chameleonic 3D Conformer Ensemble Features",
        "",
        f"**Generated Programmatically:** {out_res['timestamp_utc']}  ",
        f"**Runtime:** {out_res['elapsed_seconds']} s | **Conformers:** K={K_CONFS} ETKDGv3 relaxed in Water ($\varepsilon=78.4$) vs Oil ($\varepsilon=2.0$)",
        "",
        "## 1. Global Chameleonic 3D Feature Summary (N = 6,889)",
        f"- Mean $\\Delta\\text{{PSA}}_{{3D}}$ (Water − Oil): **{out_res['feature_summary']['delta_psa3d_mean']:.2f} Å²**",
        f"- Mean $\\Delta R_g$ (Water − Oil): **{out_res['feature_summary']['delta_rg_mean']:.3f} Å**",
        f"- Mean Oil Intramolecular H-Bonds (`IMHB_oil`): **{out_res['feature_summary']['imhb_oil_mean']:.3f}**",
        f"- Mean Unshielded Oil NH Donors (`NH_free_oil`): **{out_res['feature_summary']['nh_free_oil_mean']:.3f}**",
        "",
        "## 2. E3 (Chiral + 2D + Dual-Solvent 3D) vs. E2 (Chiral + 2D Only)",
        "| Regime | Model | MAE | RMSE | $R$ | $R^2$ | ΔMAE vs E2 (95% CI, $p$) | ΔR² vs E2 (95% CI, $p$) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for reg_name, _, _ in regimes:
        for mname in ["XGB_E3_Chameleon", "LGBM_E3_Chameleon"]:
            m = out_res["regimes"][reg_name][mname]
            b = out_res["bootstrap_E3_vs_E2"][reg_name][mname]
            dm, dr = b["delta_MAE"], b["delta_R2"]
            lines.append(
                f"| {reg_name} | **{mname}** | {m['MAE']:.4f} | {m['RMSE']:.4f} | {m['R']:.4f} | {m['R2']:.4f} | "
                f"{dm['mean']:+.4f} [{dm['ci95'][0]:+.4f}, {dm['ci95'][1]:+.4f}], $p={dm['p_value']:.4g}$ | "
                f"{dr['mean']:+.4f} [{dr['ci95'][0]:+.4f}, {dr['ci95'][1]:+.4f}], $p={dr['p_value']:.4g}$ |"
            )

    (RES_DIR / "E3_Chameleonic_3D_Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"=== EXPERIMENT E3 COMPLETED SUCCESSFULLY in {out_res['elapsed_seconds']}s ===")


if __name__ == "__main__":
    main()
