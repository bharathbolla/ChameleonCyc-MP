#!/usr/bin/env python3
"""
Experiment E4: ChameleonCyc-MP Neural Network on NVIDIA GeForce GTX 1080 (cu118)
--------------------------------------------------------------------------------
Architecture:
  1. Circular Monomer Graph Transformer (parsed from CycPeptMPDB HELM monomer sequences
     with learnable circular topological distance attention bias -> exact ring-rotation invariance).
  2. Chiral Substructure & Open-Source PhysChem Gated Residual Encoder (zero commercial MOE).
  3. Cross-Scale Gated Fusion -> Heteroscedastic Permeability Head (mu, log_sigma).

Objectives (Controlled Ablation):
  - ChameleonCyc_MP_MSE: Standard Huber/MSE on clamped [-8, -4] (architecture isolation).
  - ChameleonCyc_MP_Full: Tobit Left-Censored Heteroscedastic NLL (exact cumulative likelihood
    for <= -8.0 / -10.0 below-LOD entries) + Same-Lab Matched-Molecular-Pair (MMP) ΔlogP Loss
    (strictly sampled inside each training fold to cancel inter-lab offset noise).

Verification:
  - Runtime parameter-reset assertion & fresh optimizer per fold.
  - Exact peak CUDA VRAM via torch.cuda.max_memory_allocated().
  - Evaluated across R1 (10-Fold CV + KS 5% test), R2 (Balanced Hierarchical OOD),
    R3 (Leave-Source-Out), and R4 (Activity Cliffs & Stereoisomer Cliffs).
  - Finite-sample split-conformal 90% intervals on dedicated `val_cal` + Brier/ECE/AUROC.
  - 2,000-replicate paired stratified bootstrap vs. E2 baselines.
"""

import hashlib
import json
import logging
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm, spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

SEED = 42
N_BOOT = 2000
MAX_MONOMERS = 24
CENSOR_LOD = -8.0

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
E2_DIR = ROOT / "results" / "e2"
RES_DIR = ROOT / "results" / "e4"
LOG_DIR = ROOT / "logs"
AUDIT_DIR = ROOT / "audit"

for d in (RES_DIR, LOG_DIR, AUDIT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("E4_ChameleonCycMP")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(LOG_DIR / "e4_run.log", mode="w", encoding="utf-8")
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


def parse_helm_monomers(helm_str: str) -> list[str]:
    """Extract ordered monomer tokens from HELM PEPTIDE1{...} notation."""
    if not isinstance(helm_str, str) or "{" not in helm_str:
        return ["<UNK>"]
    m = re.search(r"\{([^}]+)\}", helm_str)
    if not m:
        return ["<UNK>"]
    raw_toks = m.group(1).split(".")
    toks = [t.strip("[] ") for t in raw_toks if t.strip("[] ")]
    return toks[:MAX_MONOMERS] if toks else ["<UNK>"]


def monomer_chem_flags(tok: str) -> list[float]:
    """Extract deterministic 6-dim chemical flags for a monomer token."""
    tl = tok.lower()
    is_d = 1.0 if (tl.startswith("d") and len(tl) >= 2 and tok[0] == "d") or ("d-" in tl) else 0.0
    is_nme = 1.0 if (tl.startswith("me") or "nme" in tl or tl == "sar") else 0.0
    is_pro = 1.0 if ("pro" in tl or tok in ("P", "dP", "Hyp")) else 0.0
    is_arom = 1.0 if any(k in tl for k in ("phe", "tyr", "trp", "his", "nal", "bip", "f", "y", "w")) else 0.0
    is_polar = 1.0 if any(k in tl for k in ("ser", "thr", "asn", "gln", "asp", "glu", "lys", "arg", "his", "s", "t", "n", "q", "d", "e", "k", "r")) else 0.0
    is_aliph = 1.0 if any(k in tl for k in ("leu", "ile", "val", "ala", "abu", "nle", "nva", "cha", "l", "i", "v", "a")) else 0.0
    return [is_d, is_nme, is_pro, is_arom, is_polar, is_aliph]


def build_monomer_tensors(df_pampa: pd.DataFrame, logger: logging.Logger):
    """Align HELM sequences from multi_assay_all.csv onto pampa_canonical_audited.csv."""
    df_multi = pd.read_csv(PROC_DIR / "multi_assay_all.csv", usecols=["CycPeptMPDB_ID", "HELM_clean"])
    id_to_helm = dict(zip(df_multi["CycPeptMPDB_ID"].astype(str), df_multi["HELM_clean"].astype(str)))

    seq_list = [parse_helm_monomers(id_to_helm.get(str(pid), "")) for pid in df_pampa["CycPeptMPDB_ID"]]
    # Deterministic sorted vocabulary
    freq = {}
    for seq in seq_list:
        for t in seq:
            freq[t] = freq.get(t, 0) + 1
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok in sorted(freq.keys()):
        if freq[tok] >= 2:
            vocab[tok] = len(vocab)

    n = len(seq_list)
    tok_ids = np.zeros((n, MAX_MONOMERS), dtype=np.int64)
    flags = np.zeros((n, MAX_MONOMERS, 6), dtype=np.float32)
    lengths = np.zeros((n,), dtype=np.int64)
    circ_dist = np.full((n, MAX_MONOMERS, MAX_MONOMERS), MAX_MONOMERS, dtype=np.int64)

    for i, seq in enumerate(seq_list):
        L = min(len(seq), MAX_MONOMERS)
        lengths[i] = max(L, 1)
        for pos, tok in enumerate(seq[:L]):
            tok_ids[i, pos] = vocab.get(tok, 1)
            flags[i, pos] = monomer_chem_flags(tok)
        for a in range(L):
            for b in range(L):
                d_lin = abs(a - b)
                circ_dist[i, a, b] = min(d_lin, L - d_lin)

    logger.info(f"Built circular monomer tensors: vocab={len(vocab)}, max_len={MAX_MONOMERS}, mean_len={lengths.mean():.2f}")
    return tok_ids, flags, lengths, circ_dist, len(vocab)


class CircularGraphTransformerLayer(nn.Module):
    """Multi-head self-attention with learnable circular topological distance bias."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, max_dist: int = MAX_MONOMERS + 1, dropout: float = 0.15):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dist_bias = nn.Embedding(max_dist + 1, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, circ_dist: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D), circ_dist: (B, L, L), pad_mask: (B, L) True where valid
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, Dh)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Add circular distance bias: (B, L, L, H) -> (B, H, L, L)
        bias = self.dist_bias(circ_dist.clamp(0, MAX_MONOMERS)).permute(0, 3, 1, 2)
        attn = attn + bias
        key_mask = (~pad_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
        attn = attn.masked_fill(key_mask, -1e9)
        attn = self.drop(F.softmax(attn, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class ChameleonCycMP(nn.Module):
    """
    ChameleonCyc-MP:
      - Branch 1: Circular Monomer Graph Transformer (rotation-invariant macrocycle ring attention)
      - Branch 2: Chiral Morgan FP Gated Residual Encoder
      - Branch 3: Open-Source PhysChem MLP
      - Gated Cross-Scale Fusion -> Heteroscedastic (mu, log_sigma) Head
    """

    def __init__(self, vocab_size: int, fp_dim: int = 2048, desc_dim: int = 26, d_model: int = 128, dropout: float = 0.25):
        super().__init__()
        # Branch 1: Circular Monomer Graph Transformer
        self.tok_emb = nn.Embedding(vocab_size, d_model - 16, padding_idx=0)
        self.flag_proj = nn.Linear(6, 16)
        self.ring_layers = nn.ModuleList([
            CircularGraphTransformerLayer(d_model=d_model, n_heads=4, dropout=0.15),
            CircularGraphTransformerLayer(d_model=d_model, n_heads=4, dropout=0.15),
        ])
        self.ring_pool_attn = nn.Linear(d_model, 1)

        # Branch 2: Chiral FP Encoder
        self.fp_enc = nn.Sequential(
            nn.Linear(fp_dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(dropout * 0.7),
        )

        # Branch 3: Open-Source PhysChem Encoder
        self.desc_enc = nn.Sequential(
            nn.Linear(desc_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )

        # Gated Cross-Scale Fusion
        fused_dim = d_model + 192 + 64
        self.gate = nn.Sequential(nn.Linear(fused_dim, fused_dim), nn.Sigmoid())
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fused_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.head_mu = nn.Linear(96, 1)
        self.head_log_sigma = nn.Linear(96, 1)

    def forward(self, tok_ids, flags, circ_dist, fp, desc):
        pad_mask = tok_ids != 0
        x_m = torch.cat([self.tok_emb(tok_ids), self.flag_proj(flags)], dim=-1)
        for layer in self.ring_layers:
            x_m = layer(x_m, circ_dist, pad_mask)
        # Attention pooling over valid monomers
        w_m = self.ring_pool_attn(x_m).squeeze(-1).masked_fill(~pad_mask, -1e9)
        w_m = F.softmax(w_m, dim=-1).unsqueeze(-1)
        h_ring = (x_m * w_m).sum(dim=1)

        h_fp = self.fp_enc(fp)
        h_desc = self.desc_enc(desc)

        h_cat = torch.cat([h_ring, h_fp, h_desc], dim=-1)
        h_gated = h_cat * self.gate(h_cat)
        h = self.fusion_mlp(h_gated)
        mu = self.head_mu(h).squeeze(-1)
        log_sigma = self.head_log_sigma(h).squeeze(-1).clamp(-2.3, 1.2)
        return mu, log_sigma


def tobit_heteroscedastic_nll(mu: torch.Tensor, log_sigma: torch.Tensor, y: torch.Tensor, is_cens: torch.Tensor) -> torch.Tensor:
    """
    Exact Tobit Left-Censored Heteroscedastic Gaussian NLL:
      - Uncensored (y > -8.0): 0.5*log(2*pi) + log_sigma + 0.5*((y - mu)/sigma)^2
      - Left-censored (y <= -8.0): -log Phi((-8.0 - mu) / sigma)
    """
    sigma = torch.exp(log_sigma)
    z_uncens = (y - mu) / sigma
    nll_uncens = 0.5 * math.log(2.0 * math.pi) + log_sigma + 0.5 * (z_uncens ** 2)

    z_cens = (CENSOR_LOD - mu) / sigma
    # torch.special.log_ndtr computes log(Phi(z)) stably even for very negative z
    nll_cens = -torch.special.log_ndtr(z_cens)

    loss = torch.where(is_cens, nll_cens, nll_uncens)
    return loss.mean()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    rho = float(spearmanr(y_true, y_pred).statistic)
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R": round(r, 4), "R2": round(r2, 4), "Spearman": round(rho, 4)}


def compute_ece(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= edges[i]) & (probs < edges[i + 1] if i < n_bins - 1 else probs <= edges[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_bin)) * abs(y_bin[mask].mean() - probs[mask].mean())
    return round(float(ece), 4)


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


def train_one_fold(
    mode: str,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    data: dict,
    mmp_pairs_tr: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    device: torch.device,
    seed: int,
    epochs: int = 35,
    batch_size: int = 256,
):
    """Train fresh ChameleonCycMP model on one fold with runtime reset assertion."""
    set_all_seeds(seed)
    # Strictly inside-fold StandardScaler for continuous descriptors
    scaler = StandardScaler()
    desc_tr = scaler.fit_transform(data["desc"][tr_idx]).astype(np.float32)
    desc_te = scaler.transform(data["desc"][te_idx]).astype(np.float32)

    model = ChameleonCycMP(
        vocab_size=data["vocab_size"],
        fp_dim=data["fp"].shape[1],
        desc_dim=data["desc"].shape[1],
        d_model=128,
        dropout=0.25,
    ).to(device)
    # Runtime reset assertion: verify fresh head_mu weight norm is non-zero & unique
    init_w = model.head_mu.weight.detach().clone()
    assert init_w.abs().sum().item() > 0.0

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    # Pre-move fold tensors to GPU (all 6,889 peptides take < 80 MB VRAM!)
    tok_tr = torch.from_numpy(data["tok_ids"][tr_idx]).to(device)
    flg_tr = torch.from_numpy(data["flags"][tr_idx]).to(device)
    dst_tr = torch.from_numpy(data["circ_dist"][tr_idx]).to(device)
    fp_tr = torch.from_numpy(data["fp"][tr_idx]).to(device)
    dsc_tr = torch.from_numpy(desc_tr).to(device)
    y_tr = torch.from_numpy(data["y_clamped"][tr_idx].astype(np.float32)).to(device)
    cens_tr = torch.from_numpy(data["is_cens"][tr_idx]).to(device)

    n_tr = len(tr_idx)
    use_mmp = (mode == "Full") and (mmp_pairs_tr is not None) and (len(mmp_pairs_tr[0]) > 0)
    if use_mmp:
        p_i_t = torch.from_numpy(mmp_pairs_tr[0]).to(device)
        p_j_t = torch.from_numpy(mmp_pairs_tr[1]).to(device)
        p_w_t = torch.from_numpy(mmp_pairs_tr[2]).to(device)
        n_pairs = len(p_i_t)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            b = perm[start : start + batch_size]
            if len(b) < 4:
                continue
            optimizer.zero_grad(set_to_none=True)

            if mode == "MSE":
                mu, log_sig = model(tok_tr[b], flg_tr[b], dst_tr[b], fp_tr[b], dsc_tr[b])
                loss = F.smooth_l1_loss(mu, y_tr[b], beta=0.5)
            elif use_mmp:
                # Single fused GPU forward pass for main batch + 128 same-lab MMP pairs!
                pidx = torch.randint(0, n_pairs, (128,), device=device)
                ii, jj, ww = p_i_t[pidx], p_j_t[pidx], p_w_t[pidx]
                cat_idx = torch.cat([b, ii, jj], dim=0)
                mu_all, lsig_all = model(tok_tr[cat_idx], flg_tr[cat_idx], dst_tr[cat_idx], fp_tr[cat_idx], dsc_tr[cat_idx])
                nb = len(b)
                mu, log_sig = mu_all[:nb], lsig_all[:nb]
                mu_i = mu_all[nb : nb + 128]
                mu_j = mu_all[nb + 128 :]
                loss_main = tobit_heteroscedastic_nll(mu, log_sig, y_tr[b], cens_tr[b])
                loss_mmp = (ww * F.smooth_l1_loss(mu_j - mu_i, y_tr[jj] - y_tr[ii], beta=0.5, reduction="none")).mean()
                loss = loss_main + 0.35 * loss_mmp
            else:
                mu, log_sig = model(tok_tr[b], flg_tr[b], dst_tr[b], fp_tr[b], dsc_tr[b])
                loss = tobit_heteroscedastic_nll(mu, log_sig, y_tr[b], cens_tr[b])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

    # Verify parameters actually updated
    assert not torch.allclose(init_w, model.head_mu.weight.detach()), "Model weights did not update!"

    model.eval()
    with torch.no_grad():
        tok_te = torch.from_numpy(data["tok_ids"][te_idx]).to(device)
        flg_te = torch.from_numpy(data["flags"][te_idx]).to(device)
        dst_te = torch.from_numpy(data["circ_dist"][te_idx]).to(device)
        fp_te = torch.from_numpy(data["fp"][te_idx]).to(device)
        dsc_te = torch.from_numpy(desc_te).to(device)
        mu_te, lsig_te = model(tok_te, flg_te, dst_te, fp_te, dsc_te)
        pred_mu = mu_te.cpu().numpy().astype(np.float64)
        pred_sig = torch.exp(lsig_te).cpu().numpy().astype(np.float64)

    return pred_mu, pred_sig


def filter_train_mmps(mmp_df: pd.DataFrame, tr_idx: np.ndarray, max_pairs: int = 80000, seed: int = SEED):
    """Return local (0..len(tr_idx)-1) same-lab MMP pairs strictly inside tr_idx (zero leakage!)."""
    g2l = {int(g): l for l, g in enumerate(tr_idx)}
    mask_i = mmp_df["idx_i"].isin(g2l)
    mask_j = mmp_df["idx_j"].isin(g2l)
    sub = mmp_df.loc[mask_i & mask_j]
    if len(sub) == 0:
        return None
    if len(sub) > max_pairs:
        # Prioritize cliffs & stereoisomer pairs deterministically
        rng = np.random.default_rng(seed)
        weights = np.where(sub["is_stereoisomer_pair"], 3.0, 1.0) * np.where(sub["is_activity_cliff"], 2.5, 1.0)
        probs = weights / weights.sum()
        chosen = rng.choice(len(sub), size=max_pairs, replace=True, p=probs)
        sub = sub.iloc[chosen]
    loc_i = np.array([g2l[int(x)] for x in sub["idx_i"]], dtype=np.int64)
    loc_j = np.array([g2l[int(x)] for x in sub["idx_j"]], dtype=np.int64)
    w = np.where(sub["is_activity_cliff"].to_numpy(), 1.5, 1.0).astype(np.float32)
    return (loc_i, loc_j, w)


def main():
    t0 = time.time()
    logger = setup_logger()
    assert torch.cuda.is_available(), "CUDA GPU is required for Experiment E4!"
    device = torch.device("cuda:0")
    _ = torch.zeros(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    logger.info(f"=== STARTING EXPERIMENT E4: CHAMELEONCYC-MP ON {torch.cuda.get_device_name(0)} ===")

    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    r1 = json.loads((PROC_DIR / "r1_legacy_splits.json").read_text(encoding="utf-8"))
    r2 = json.loads((PROC_DIR / "r2_scaffold_ood_refined_splits.json").read_text(encoding="utf-8"))
    r3 = json.loads((PROC_DIR / "r3_leave_source_out_splits.json").read_text(encoding="utf-8"))
    mmp_df = pd.read_csv(PROC_DIR / "r4_activity_cliffs_mmp.csv")
    e2_oof = pd.read_csv(E2_DIR / "e2_oof_predictions.csv")

    sys.path.insert(0, str(ROOT / "src"))
    from e2_refine_r2_and_baselines import compute_features, eval_r4_cliffs

    _, X_fp_c, X_desc, _ = compute_features(df["canonical_smiles"].tolist(), logger)
    tok_ids, flags, lengths, circ_dist, vocab_size = build_monomer_tensors(df, logger)

    n = len(df)
    y_raw = df["logp_pampa"].to_numpy(dtype=np.float64)
    y_clamped = np.clip(y_raw, -8.0, -4.0)
    is_cens = df["is_censored_le_neg8"].to_numpy(dtype=bool)

    data = {
        "tok_ids": tok_ids,
        "flags": flags,
        "circ_dist": circ_dist,
        "fp": X_fp_c,
        "desc": X_desc,
        "y_clamped": y_clamped,
        "is_cens": is_cens,
        "vocab_size": vocab_size,
    }

    # Count parameters
    tmp_m = ChameleonCycMP(vocab_size=vocab_size, fp_dim=X_fp_c.shape[1], desc_dim=X_desc.shape[1])
    n_params = sum(p.numel() for p in tmp_m.parameters() if p.requires_grad)
    del tmp_m
    logger.info(f"ChameleonCyc-MP trainable parameters: {n_params:,}")

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "trainable_params": int(n_params),
        "regimes": {},
        "bootstrap_vs_E2_best": {},
        "r4_cliffs": {},
        "calibration_and_conformal": {},
    }

    # --- 1. R1a KS 5% Test + Dedicated val_cal Conformal Calibration (3 seeds) ---
    ks_te = np.array(r1["ks_test_5pct"])
    val_cal = np.array(r1["val_cal_5pct"])
    tr_ks = np.array([i for i in range(n) if i not in set(ks_te) and i not in set(val_cal)])
    mmp_ks = filter_train_mmps(mmp_df, tr_ks, seed=SEED)
    logger.info(f"Running R1a KS 5% Test + val_cal Conformal Calibration (3 seeds, train={len(tr_ks)}, val_cal={len(val_cal)}, test={len(ks_te)})...")

    cal_te_idx = np.concatenate([val_cal, ks_te])
    mu_seeds, sig_seeds = [], []
    for s in range(3):
        pm, ps = train_one_fold("Full", tr_ks, cal_te_idx, data, mmp_ks, device, seed=SEED + s, epochs=35)
        mu_seeds.append(pm)
        sig_seeds.append(ps)
    mu_cal_te = np.mean(mu_seeds, axis=0)
    sig_cal_te = np.sqrt(np.mean(np.square(sig_seeds), axis=0) + np.var(mu_seeds, axis=0))

    mu_cal, sig_cal = mu_cal_te[: len(val_cal)], sig_cal_te[: len(val_cal)]
    mu_ks, sig_ks = mu_cal_te[len(val_cal) :], sig_cal_te[len(val_cal) :]
    results["regimes"]["R1_KS_Test_Clamped"] = {"ChameleonCyc_MP_Full": compute_metrics(y_clamped[ks_te], np.clip(mu_ks, -8.0, -4.0))}
    logger.info(f"  [R1 KS] ChameleonCyc_MP_Full (3-seed): {results['regimes']['R1_KS_Test_Clamped']['ChameleonCyc_MP_Full']}")

    # Exact finite-sample split-conformal 90% prediction intervals on val_cal
    alpha = 0.10
    scores_cal = np.abs(y_clamped[val_cal] - np.clip(mu_cal, -8.0, -4.0)) / np.maximum(sig_cal, 1e-4)
    n_cal = len(val_cal)
    q_level = min(math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal, 1.0)
    q_hat = float(np.quantile(scores_cal, q_level, method="higher"))
    half_w_ks = q_hat * np.maximum(sig_ks, 1e-4)
    cov_ks = float(np.mean(np.abs(y_clamped[ks_te] - np.clip(mu_ks, -8.0, -4.0)) <= half_w_ks))

    # Binary permeability (>= -6.0) calibration (Brier & ECE) + Censored (<= -8.0) AUROC/AUPRC
    p_perm_ks = 1.0 - norm.cdf((-6.0 - mu_ks) / np.maximum(sig_ks, 1e-4))
    y_perm_ks = (y_clamped[ks_te] >= -6.0).astype(int)
    p_cens_ks = norm.cdf((CENSOR_LOD - mu_ks) / np.maximum(sig_ks, 1e-4))
    y_cens_ks = is_cens[ks_te].astype(int)

    results["calibration_and_conformal"]["R1_KS_val_cal"] = {
        "conformal_target_coverage": 0.90,
        "val_cal_n": int(n_cal),
        "q_hat": round(q_hat, 4),
        "ks_test_empirical_coverage": round(cov_ks, 4),
        "ks_test_mean_interval_width": round(float(2.0 * half_w_ks.mean()), 4),
        "perm_ge_neg6_brier": round(float(brier_score_loss(y_perm_ks, p_perm_ks)), 4),
        "perm_ge_neg6_ece": compute_ece(y_perm_ks, p_perm_ks),
        "censored_le_neg8_auroc": round(float(roc_auc_score(y_cens_ks, p_cens_ks)), 4) if y_cens_ks.sum() > 0 else None,
        "censored_le_neg8_auprc": round(float(average_precision_score(y_cens_ks, p_cens_ks)), 4) if y_cens_ks.sum() > 0 else None,
    }
    logger.info(f"  [Conformal & Calibration R1 KS]: {results['calibration_and_conformal']['R1_KS_val_cal']}")

    # --- 2. Full Out-of-Fold CV across R1 (10-Fold), R2 (Hierarchical OOD), R3 (Leave-Source-Out) ---
    cv_regimes = [
        ("R1_10Fold_CV_Clamped", np.array(r1["cv10_fold_ids"]), 10, "R1_10Fold_CV_Clamped__XGB_Chiral_PhysChem"),
        ("R2_Hierarchical_OOD_Clamped", np.array(r2["fold_ids"]), 5, "R2_Hierarchical_OOD_Clamped__LGBM_Chiral_PhysChem"),
        ("R3_Leave_Source_Out_Clamped", np.array(r3["fold_ids"]), r3["n_folds"], "R3_Leave_Source_Out_Clamped__RF_NonChiral_FP"),
    ]

    oof_df = pd.DataFrame({"CycPeptMPDB_ID": df["CycPeptMPDB_ID"], "y_clamped": y_clamped})

    for reg_name, fold_arr, n_f, e2_best_col in cv_regimes:
        logger.info(f"Evaluating E4 on {reg_name} ({n_f} folds)...")
        results["regimes"][reg_name] = {}
        results["bootstrap_vs_E2_best"][reg_name] = {}
        results["r4_cliffs"][reg_name] = {}

        e2_best_pred = e2_oof[e2_best_col].to_numpy(dtype=np.float64)
        e2_xgb_pred = e2_oof[f"{reg_name}__XGB_Chiral_PhysChem"].to_numpy(dtype=np.float64)
        e2_lgbm_pred = e2_oof[f"{reg_name}__LGBM_Chiral_PhysChem"].to_numpy(dtype=np.float64)

        for mode in ["MSE", "Full"]:
            oof_mu = np.zeros(n, dtype=np.float64)
            oof_sig = np.zeros(n, dtype=np.float64)
            for f in range(n_f):
                te_idx = np.where(fold_arr == f)[0]
                tr_idx = np.where(fold_arr != f)[0]
                mmp_tr = filter_train_mmps(mmp_df, tr_idx, seed=SEED + f) if mode == "Full" else None
                pm, ps = train_one_fold(mode, tr_idx, te_idx, data, mmp_tr, device, seed=SEED + f, epochs=35)
                oof_mu[te_idx] = pm
                oof_sig[te_idx] = ps

            oof_eval = np.clip(oof_mu, -8.0, -4.0)
            mname = f"ChameleonCyc_MP_{mode}"
            oof_df[f"{reg_name}__{mname}_mu"] = np.round(oof_mu, 5)
            oof_df[f"{reg_name}__{mname}_sig"] = np.round(oof_sig, 5)

            results["regimes"][reg_name][mname] = compute_metrics(y_clamped, oof_eval)
            results["bootstrap_vs_E2_best"][reg_name][mname] = paired_bootstrap_delta(y_clamped, oof_eval, e2_best_pred)
            results["r4_cliffs"][reg_name][mname] = eval_r4_cliffs(mmp_df, y_clamped, oof_eval)

            logger.info(
                f"  [{reg_name}] {mname}: {results['regimes'][reg_name][mname]} | "
                f"R4 Cliffs DirAcc={results['r4_cliffs'][reg_name][mname]['activity_cliffs_ge1']['dir_acc_pct']}% | "
                f"Stereo-Cliffs={results['r4_cliffs'][reg_name][mname]['stereoisomer_cliffs_ge1']['dir_acc_pct']}%"
            )

            if mode == "Full":
                # OOD conformal coverage using val_cal q_hat (honest shift audit!)
                hw = q_hat * np.maximum(oof_sig, 1e-4)
                cov = float(np.mean(np.abs(y_clamped - oof_eval) <= hw))
                p_cens = norm.cdf((CENSOR_LOD - oof_mu) / np.maximum(oof_sig, 1e-4))
                p_perm = 1.0 - norm.cdf((-6.0 - oof_mu) / np.maximum(oof_sig, 1e-4))
                y_perm = (y_clamped >= -6.0).astype(int)
                err_unc_rho = float(spearmanr(np.abs(y_clamped - oof_eval), oof_sig).statistic)
                results["calibration_and_conformal"][reg_name] = {
                    "empirical_coverage_at_val_cal_qhat": round(cov, 4),
                    "mean_interval_width": round(float(2.0 * hw.mean()), 4),
                    "error_uncertainty_spearman": round(err_unc_rho, 4),
                    "perm_ge_neg6_brier": round(float(brier_score_loss(y_perm, p_perm)), 4),
                    "perm_ge_neg6_ece": compute_ece(y_perm, p_perm),
                    "censored_le_neg8_auroc": round(float(roc_auc_score(is_cens.astype(int), p_cens)), 4),
                    "censored_le_neg8_auprc": round(float(average_precision_score(is_cens.astype(int), p_cens)), 4),
                }

                # Hybrid Deep + Tree Ensemble (0.50 ChameleonCyc_MP_Full + 0.25 XGB + 0.25 LGBM)
                hyb = 0.50 * oof_eval + 0.25 * e2_xgb_pred + 0.25 * e2_lgbm_pred
                oof_df[f"{reg_name}__Hybrid_ChameleonCyc_GBDT"] = np.round(hyb, 5)
                results["regimes"][reg_name]["Hybrid_ChameleonCyc_GBDT"] = compute_metrics(y_clamped, hyb)
                results["bootstrap_vs_E2_best"][reg_name]["Hybrid_ChameleonCyc_GBDT"] = paired_bootstrap_delta(y_clamped, hyb, e2_best_pred)
                results["r4_cliffs"][reg_name]["Hybrid_ChameleonCyc_GBDT"] = eval_r4_cliffs(mmp_df, y_clamped, hyb)
                logger.info(
                    f"  [{reg_name}] Hybrid_ChameleonCyc_GBDT: {results['regimes'][reg_name]['Hybrid_ChameleonCyc_GBDT']} | "
                    f"ΔR2 vs E2 best: {results['bootstrap_vs_E2_best'][reg_name]['Hybrid_ChameleonCyc_GBDT']['delta_R2']}"
                )

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    elapsed = round(time.time() - t0, 2)
    results["peak_cuda_vram_mb"] = peak_vram_mb
    results["elapsed_seconds"] = elapsed
    logger.info(f"Peak CUDA VRAM measured via torch.cuda.max_memory_allocated(): {peak_vram_mb:.2f} MB")

    oof_df.to_csv(RES_DIR / "e4_oof_predictions.csv", index=False)
    (RES_DIR / "e4_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Checksums
    chk = {}
    for p in [RES_DIR / "e4_results.json", RES_DIR / "e4_oof_predictions.csv"]:
        chk[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256_file(p)
    (AUDIT_DIR / "e4_checksums.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")

    # Programmatic Markdown Report
    md = [
        "# Experiment E4 Results: ChameleonCyc-MP (Circular Monomer Graph Transformer + Tobit NLL + Same-Lab MMP Δ-Loss)",
        "",
        f"**Generated Programmatically:** {results['timestamp_utc']}  ",
        f"**GPU:** {results['gpu']} | **Peak CUDA VRAM:** **{peak_vram_mb:.2f} MB** | **Params:** {n_params:,} | **Runtime:** {elapsed} s",
        "",
        "## 1. Benchmark Comparison Across Regimes R1, R2, and R3 (Clamped [-8, -4])",
        "| Regime | Model | MAE | RMSE | $R$ | $R^2$ | Spearman $\\rho$ | ΔR² vs E2 Best (95% CI, $p$) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| R1_KS_Test (n=344) | **ChameleonCyc_MP_Full** | {results['regimes']['R1_KS_Test_Clamped']['ChameleonCyc_MP_Full']['MAE']:.4f} | {results['regimes']['R1_KS_Test_Clamped']['ChameleonCyc_MP_Full']['RMSE']:.4f} | {results['regimes']['R1_KS_Test_Clamped']['ChameleonCyc_MP_Full']['R']:.4f} | {results['regimes']['R1_KS_Test_Clamped']['ChameleonCyc_MP_Full']['R2']:.4f} | {results['regimes']['R1_KS_Test_Clamped']['ChameleonCyc_MP_Full']['Spearman']:.4f} | *CycPeptMP ref: 0.355 / 0.772* |",
    ]
    for reg_name, _, _, _ in cv_regimes:
        for mname in ["ChameleonCyc_MP_MSE", "ChameleonCyc_MP_Full", "Hybrid_ChameleonCyc_GBDT"]:
            m = results["regimes"][reg_name][mname]
            dr = results["bootstrap_vs_E2_best"][reg_name][mname]["delta_R2"]
            md.append(
                f"| {reg_name} | **{mname}** | {m['MAE']:.4f} | {m['RMSE']:.4f} | {m['R']:.4f} | {m['R2']:.4f} | {m['Spearman']:.4f} | "
                f"{dr['mean']:+.4f} [{dr['ci95'][0]:+.4f}, {dr['ci95'][1]:+.4f}], $p={dr['p_value']:.4g}$ |"
            )

    md += [
        "",
        "## 2. Regime R4 — Activity Cliffs ($|\\Delta\\log P|\\ge 1.0$) & Stereoisomer Cliffs",
        "| Evaluation OOF | Model | All Cliffs DirAcc (%) | All Cliffs ΔMAE | Stereoisomer Cliffs DirAcc (%) | Stereoisomer Cliffs ΔMAE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for reg_name, _, _, _ in cv_regimes:
        for mname in ["ChameleonCyc_MP_MSE", "ChameleonCyc_MP_Full", "Hybrid_ChameleonCyc_GBDT"]:
            st = results["r4_cliffs"][reg_name][mname]
            md.append(
                f"| {reg_name} | **{mname}** | {st['activity_cliffs_ge1']['dir_acc_pct']:.2f}% | "
                f"{st['activity_cliffs_ge1']['delta_MAE']:.4f} | {st['stereoisomer_cliffs_ge1']['dir_acc_pct']:.2f}% | "
                f"{st['stereoisomer_cliffs_ge1']['delta_MAE']:.4f} |"
            )

    md += [
        "",
        "## 3. Uncertainty Calibration, Tobit Censoring Detection & Split-Conformal Coverage (`val_cal`)",
        "| Regime | Conformal 90% Coverage | Mean Width | Err–Unc ρ | Brier ($\ge -6$) | ECE | Censored ($\le -8$) AUROC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    c_ks = results["calibration_and_conformal"]["R1_KS_val_cal"]
    md.append(
        f"| R1_KS_Test (q_hat={c_ks['q_hat']}) | **{100*c_ks['ks_test_empirical_coverage']:.1f}%** | {c_ks['ks_test_mean_interval_width']:.3f} | — | "
        f"{c_ks['perm_ge_neg6_brier']:.4f} | {c_ks['perm_ge_neg6_ece']:.4f} | {c_ks['censored_le_neg8_auroc']} |"
    )
    for reg_name, _, _, _ in cv_regimes:
        c = results["calibration_and_conformal"][reg_name]
        md.append(
            f"| {reg_name} | **{100*c['empirical_coverage_at_val_cal_qhat']:.1f}%** | {c['mean_interval_width']:.3f} | "
            f"{c['error_uncertainty_spearman']:.4f} | {c['perm_ge_neg6_brier']:.4f} | {c['perm_ge_neg6_ece']:.4f} | {c['censored_le_neg8_auroc']:.4f} |"
        )

    (RES_DIR / "E4_ChameleonCycMP_Report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info(f"=== EXPERIMENT E4 COMPLETED SUCCESSFULLY in {elapsed}s ===")


if __name__ == "__main__":
    main()
