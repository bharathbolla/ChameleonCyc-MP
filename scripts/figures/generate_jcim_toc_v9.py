#!/usr/bin/env python3
"""
Generates the upgraded v9_FINAL ACS JCIM Table of Contents (TOC) Graphic:
  Exact ACS JCIM dimensions: 3.25 x 1.75 inches @ 300 DPI (975 x 525 px)
  Pure white canvas, pitch-black #000000 typography, real RDKit epimer cliff structures,
  reflecting the complete v9_FINAL story (Chirality + 4D-Plus IMHBs + Top-K SAE + Causal + Adaptive Conformal).
Saved to:
  CycPep Modeling/JCIM_Submission_Versions/v9_FINAL/JCIM_TOC_Graphic_3.25x1.75in_300DPI.png
"""

from pathlib import Path
import io
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "processed" / "pampa_canonical_audited.csv"
OUT_V9 = ROOT / "JCIM_Submission_Versions" / "v9_FINAL" / "JCIM_TOC_Graphic_3.25x1.75in_300DPI.png"
OUT_V9.parent.mkdir(parents=True, exist_ok=True)


def render_mol_img(smi, highlight_rgb):
    mol = Chem.MolFromSmiles(smi)
    centers = [i for i, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=False)]
    hcols = {centers[-1]: highlight_rgb} if centers else {}
    img = Draw.MolToImage(mol, size=(340, 290), highlightAtoms=list(hcols.keys()), highlightAtomColors=hcols)
    return img


def main():
    df = pd.read_csv(DATA_CSV)
    s_5635 = df.loc[df["CycPeptMPDB_ID"] == 5635, "canonical_smiles"].values[0]
    s_5634 = df.loc[df["CycPeptMPDB_ID"] == 5634, "canonical_smiles"].values[0]
    im_s = render_mol_img(s_5635, (0.91, 0.30, 0.24))
    im_r = render_mol_img(s_5634, (0.10, 0.74, 0.61))

    # Exact ACS JCIM 3.25 x 1.75 in @ 300 DPI
    fig = plt.figure(figsize=(3.25, 1.75), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    def card(x, y, w, h, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.035",
                                    facecolor=fc, edgecolor=ec, lw=1.1, zorder=1))

    # Left Card: 65.9% D/L Epimers
    card(0.018, 0.04, 0.345, 0.92, "#F8FAFC", "#1E293B")
    ax.text(0.1905, 0.90, "65.9% D/L Epimers", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#000000")
    ax_s = fig.add_axes([0.025, 0.30, 0.165, 0.52]); ax_s.imshow(im_s); ax_s.axis("off")
    ax_r = fig.add_axes([0.192, 0.30, 0.165, 0.52]); ax_r.imshow(im_r); ax_r.axis("off")
    ax.text(0.098, 0.21, "S: −7.21", ha="center", va="center", fontsize=5.0, fontweight="bold", color="#922B21")
    ax.text(0.265, 0.21, "R: −5.39 (66×)", ha="center", va="center", fontsize=5.0, fontweight="bold", color="#0E6251")
    ax.text(0.1905, 0.105, "1 Flip = 66× Jump", ha="center", va="center", fontsize=5.3, style="italic", fontweight="bold", color="#000000")

    # Arrow 1
    ax.add_patch(FancyArrowPatch((0.370, 0.50), (0.402, 0.50), arrowstyle="-|>,head_length=4,head_width=2.8", color="#0F172A", lw=1.3))

    # Center Card: Open-Source Disentanglement + 4D + Causal
    card(0.408, 0.04, 0.285, 0.92, "#EBF5FB", "#1F618D")
    ax.text(0.5505, 0.885, "Open-Source\nCausal & 4D AI", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#000000", linespacing=1.15)
    pills = [
        (0.66, "#D1F2EB", "#0E6251", "Chiral 2D + ESM-2 35M"),
        (0.47, "#EDE7F6", "#6C3483", "4D-Plus IMHB (+1.32)"),
        (0.28, "#FEF9E7", "#B7950B", "Top-K SAE + DoWhy"),
    ]
    for py, pfc, pec, plbl in pills:
        ax.add_patch(FancyBboxPatch((0.425, py), 0.251, 0.135, boxstyle="round,pad=0.004,rounding_size=0.025",
                                    facecolor=pfc, edgecolor=pec, lw=0.8, zorder=3))
        ax.text(0.5505, py + 0.0675, plbl, ha="center", va="center", fontsize=4.4, fontweight="bold", color="#000000", zorder=4)
    ax.text(0.5505, 0.115, "0% MOE | 0× Aug", ha="center", va="center", fontsize=5.1, style="italic", fontweight="bold", color="#000000")

    # Arrow 2
    ax.add_patch(FancyArrowPatch((0.700, 0.50), (0.732, 0.50), arrowstyle="-|>,head_length=4,head_width=2.8", color="#0F172A", lw=1.3))

    # Right Card: Verified Gains
    card(0.738, 0.04, 0.244, 0.92, "#FEF9E7", "#B7950B")
    ax.text(0.860, 0.895, "Verified Gains", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#000000")
    ax.text(0.860, 0.725, "ID R² = 0.70\nCaco-2 = 0.70", ha="center", va="center", fontsize=5.7, fontweight="bold", color="#0E6251", linespacing=1.25)
    ax.text(0.860, 0.515, "R3 Few-Shot:\n−0.13 → +0.25", ha="center", va="center", fontsize=5.3, fontweight="bold", color="#1F618D", linespacing=1.22)
    ax.text(0.860, 0.315, "4D-Plus OOD:\np = 0.003", ha="center", va="center", fontsize=5.3, fontweight="bold", color="#6C3483", linespacing=1.22)
    ax.text(0.860, 0.135, "90% Adaptive\nConformal", ha="center", va="center", fontsize=5.4, fontweight="bold", color="#000000", linespacing=1.18)

    fig.savefig(OUT_V9, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved upgraded v9 TOC Graphic (3.25x1.75 in @ 300 DPI) -> {OUT_V9} ({OUT_V9.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
