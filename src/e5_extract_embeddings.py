#!/usr/bin/env python3
"""
Fast one-time GPU extractor for Experiment E5 pretrained embeddings:
  1. DeepChem/ChemBERTa-77M-MTR  (Chemical LM on chiral SMILES)
  2. aaronfeller/PeptideCLM-23M-all (Peptide-aware Chemical LM on chiral SMILES)
  3. facebook/esm2_t12_35M_UR50D (Protein LM on HELM-mapped 20-AA sequence)
Caches to data/processed/e5_pretrained_lm_embeddings.npz for all downstream parallel agents.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from e5_dual_lm_clm_plm import extract_hf_embeddings, helm_to_aa_sequence, setup_logger

PROC_DIR = ROOT / "data" / "processed"


def main():
    logger = setup_logger()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    _ = torch.zeros(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    df = pd.read_csv(PROC_DIR / "pampa_canonical_audited.csv")
    df_multi = pd.read_csv(PROC_DIR / "multi_assay_all.csv", usecols=["CycPeptMPDB_ID", "HELM_clean"])
    id_to_helm = dict(zip(df_multi["CycPeptMPDB_ID"].astype(str), df_multi["HELM_clean"].astype(str)))

    smiles_list = df["canonical_smiles"].tolist()
    aa_seqs = [helm_to_aa_sequence(id_to_helm.get(str(pid), "")) for pid in df["CycPeptMPDB_ID"]]

    cache_path = PROC_DIR / "e5_pretrained_lm_embeddings.npz"
    if cache_path.exists():
        logger.info("Cache already exists: %s", cache_path.name)
        return

    meta = {}
    t0 = time.time()
    emb_cb = extract_hf_embeddings("DeepChem/ChemBERTa-77M-MTR", smiles_list, device, logger, max_len=256, batch_size=64)
    meta["chemberta"] = "DeepChem/ChemBERTa-77M-MTR"

    try:
        emb_pclm = extract_hf_embeddings("aaronfeller/PeptideCLM-23M-all", smiles_list, device, logger, max_len=256, batch_size=64)
        meta["pepclm"] = "aaronfeller/PeptideCLM-23M-all"
    except Exception as e:
        logger.warning("PeptideCLM-23M-all failed (%s); falling back to DeepChem/ChemBERTa-77M-MLM", e)
        emb_pclm = extract_hf_embeddings("DeepChem/ChemBERTa-77M-MLM", smiles_list, device, logger, max_len=256, batch_size=64)
        meta["pepclm"] = "DeepChem/ChemBERTa-77M-MLM"

    emb_esm2 = extract_hf_embeddings("facebook/esm2_t12_35M_UR50D", aa_seqs, device, logger, max_len=64, batch_size=128)
    meta["esm2"] = "facebook/esm2_t12_35M_UR50D"

    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    meta["peak_vram_mb"] = peak_mb
    np.savez_compressed(cache_path, chemberta=emb_cb, pepclm=emb_pclm, esm2=emb_esm2, meta=json.dumps(meta))
    logger.info(
        "ALL 3 EMBEDDINGS CACHED to %s | shapes: ChemBERTa=%s, PeptideCLM=%s, ESM2=%s | peak VRAM=%.1f MB | dt=%.1fs",
        cache_path.name, emb_cb.shape, emb_pclm.shape, emb_esm2.shape, peak_mb, time.time() - t0,
    )


if __name__ == "__main__":
    main()
