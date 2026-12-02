#!/usr/bin/env python3
"""
Renders a publication-grade ACS-1996 2D chemical structure figure (300 DPI) from real
CycPeptMPDB entries illustrating:
  Panel A: Real D/L Stereoisomer Activity Cliff (ID 5635 vs ID 5634, 2021_Comeau) —
           100% identical 2D connectivity, differing ONLY at chiral stereocenters, yet
           jumping +1.82 log units (66-fold PAMPA permeability!).
  Panel B: Real Backbone N-Methylation Shielding Cliff (same-source pair) —
           highlighting acyclic N-methyl amides ([NX3;!r5]([CH3])C(=O)) in teal vs.
           exposed amide NH donors in coral.
"""

from pathlib import Path
import io
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed" / "pampa_canonical_audited.csv"
OUT_FIG = ROOT / "manuscript" / "figures_v2_final" / "Fig2_Macrocycle_Structures_Cliffs.png"

NME_PAT = Chem.MolFromSmarts("[NX3;!r5]([CH3])C(=O)")
NH_PAT = Chem.MolFromSmarts("[NX3;H1]C(=O)")
PRO_PAT = Chem.MolFromSmarts("[NX3;r5]1CCCC1C(=O)")


def draw_mol_png(smi, hl_atoms=None, hl_colors=None, size=(760, 520)):
    mol = Chem.MolFromSmiles(smi)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.6
    opts.minFontSize = 20
    opts.maxFontSize = 28
    opts.padding = 0.04
    opts.addStereoAnnotation = True
    opts.explicitMethyl = True
    opts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))
    if hl_atoms:
        drawer.DrawMolecule(mol, highlightAtoms=hl_atoms, highlightAtomColors=hl_colors)
    else:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText()))


def main():
    df = pd.read_csv(PROC)

    # Panel A: ID 5635 (-7.21) vs ID 5634 (-5.39), 2021_Comeau (32 heavy atoms, identical 2D connectivity!)
    r_lo = df[df["CycPeptMPDB_ID"] == 5635].iloc[0]
    r_hi = df[df["CycPeptMPDB_ID"] == 5634].iloc[0]
    m_lo = Chem.MolFromSmiles(r_lo["canonical_smiles"])
    m_hi = Chem.MolFromSmiles(r_hi["canonical_smiles"])
    c_lo = dict(Chem.FindMolChiralCenters(m_lo, includeUnassigned=False))
    c_hi = dict(Chem.FindMolChiralCenters(m_hi, includeUnassigned=False))
    print("Panel A ID 5635 centers:", c_lo, "logP:", r_lo["logp_pampa"])
    print("Panel A ID 5634 centers:", c_hi, "logP:", r_hi["logp_pampa"])

    # Highlight chiral centers (coral for low-perm, teal for high-perm)
    img_a1 = draw_mol_png(r_lo["canonical_smiles"], list(c_lo.keys()), {k: (0.95, 0.72, 0.65) for k in c_lo})
    img_a2 = draw_mol_png(r_hi["canonical_smiles"], list(c_hi.keys()), {k: (0.62, 0.88, 0.82) for k in c_hi})

    # Panel B: Find a compact (<55 HA) same-source pair with low N-Me (low perm) vs high N-Me (high perm)
    sub = df[(df["heavy_atoms_calc"] <= 55) & (df["logp_pampa"] > -8.0)].copy()
    sub["n_nme"] = [len(Chem.MolFromSmiles(s).GetSubstructMatches(NME_PAT)) for s in sub["canonical_smiles"]]
    sub["n_nh"] = [len(Chem.MolFromSmiles(s).GetSubstructMatches(NH_PAT)) for s in sub["canonical_smiles"]]
    sub["n_pro"] = [len(Chem.MolFromSmiles(s).GetSubstructMatches(PRO_PAT)) for s in sub["canonical_smiles"]]

    # Pick a clean unmethylated / low-N-Me peptide (logP <= -6.8) and high-N-Me peptide (logP >= -5.2) from same source
    best_pair = None
    for src, grp in sub.groupby("Source"):
        lows = grp[(grp["n_nme"] <= 1) & (grp["logp_pampa"] <= -6.7) & (grp["n_nh"] >= 3)]
        highs = grp[(grp["n_nme"] >= 3) & (grp["logp_pampa"] >= -5.2)]
        if len(lows) > 0 and len(highs) > 0:
            lo_b = lows.sort_values("heavy_atoms_calc").iloc[0]
            hi_b = highs.sort_values("heavy_atoms_calc").iloc[0]
            best_pair = (lo_b, hi_b)
            break
    assert best_pair is not None, "Could not find Panel B N-Me pair!"
    b_lo, b_hi = best_pair
    print(f"Panel B Low  ID {b_lo['CycPeptMPDB_ID']} ({b_lo['Source']}) | logP={b_lo['logp_pampa']:.2f} | N-Me={b_lo['n_nme']} | NH={b_lo['n_nh']} | HA={b_lo['heavy_atoms_calc']}")
    print(f"Panel B High ID {b_hi['CycPeptMPDB_ID']} ({b_hi['Source']}) | logP={b_hi['logp_pampa']:.2f} | N-Me={b_hi['n_nme']} | NH={b_hi['n_nh']} | HA={b_hi['heavy_atoms_calc']}")

    def hl_nme_nh(smi):
        mol = Chem.MolFromSmiles(smi)
        hl_a, hl_c = [], {}
        for m in mol.GetSubstructMatches(NH_PAT):
            hl_a.append(m[0]); hl_c[m[0]] = (0.96, 0.72, 0.65)  # coral = exposed NH
        for m in mol.GetSubstructMatches(NME_PAT):
            for idx in (m[0], m[1]):
                hl_a.append(idx); hl_c[idx] = (0.60, 0.87, 0.80)  # teal = N-Me shield
        return list(set(hl_a)), hl_c

    a_b1, c_b1 = hl_nme_nh(b_lo["canonical_smiles"])
    a_b2, c_b2 = hl_nme_nh(b_hi["canonical_smiles"])
    img_b1 = draw_mol_png(b_lo["canonical_smiles"], a_b1, c_b1)
    img_b2 = draw_mol_png(b_hi["canonical_smiles"], a_b2, c_b2)

    # Compose 2x2 publication plate (white canvas, pitch-black #000000 typography, 300 DPI)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), dpi=300, facecolor="#FFFFFF")
    plt.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.05, wspace=0.10, hspace=0.28)

    fig.suptitle(
        "Real CycPeptMPDB Macrocycle Activity Cliffs Governing Membrane Permeability",
        fontsize=14.5, fontweight="bold", color="#000000", y=0.96
    )
    fig.text(
        0.5, 0.915,
        "A. D/L Stereoisomer Cliff (Identical 2D Connectivity; 66-Fold Permeability Jump)    |    B. Backbone N-Methylation Shielding vs. Exposed Amide NH Donors",
        ha="center", fontsize=10.5, color="#000000", style="italic"
    )

    panels = [
        (axes[0, 0], img_a1, f"A1. Low-Permeability Epimer (CycPeptMPDB ID {r_lo['CycPeptMPDB_ID']})",
         f"PAMPA logP = {r_lo['logp_pampa']:.2f}  |  MW = {r_lo['mw_calc']:.1f} Da  |  TPSA = {r_lo['tpsa_calc']:.1f} Å²\nHighlighted: α-Carbon Stereocenters (Non-Chiral 2D Blind)"),
        (axes[0, 1], img_a2, f"A2. High-Permeability Epimer (CycPeptMPDB ID {r_hi['CycPeptMPDB_ID']})",
         f"PAMPA logP = {r_hi['logp_pampa']:.2f} (ΔlogP = +{r_hi['logp_pampa']-r_lo['logp_pampa']:.2f}, 66×)  |  Identical 2D Graph\nStereochemical Inversion Enables Intramolecular Shielding"),
        (axes[1, 0], img_b1, f"B1. Exposed Amide NH Macrocycle (ID {b_lo['CycPeptMPDB_ID']})",
         f"PAMPA logP = {b_lo['logp_pampa']:.2f}  |  Acyclic N-Me = {b_lo['n_nme']}, Amide NH = {b_lo['n_nh']}\nCoral: Exposed Amide NH Donors (High Desolvation Penalty)"),
        (axes[1, 1], img_b2, f"B2. N-Methyl-Shielded Macrocycle (ID {b_hi['CycPeptMPDB_ID']})",
         f"PAMPA logP = {b_hi['logp_pampa']:.2f} (ΔlogP = +{b_hi['logp_pampa']-b_lo['logp_pampa']:.2f})  |  Acyclic N-Me = {b_hi['n_nme']}, NH = {b_hi['n_nh']}\nTeal: Acyclic N-Me Amides (Matched by Proline-Rejecting SMARTS)"),
    ]

    for ax, im, title, sub_txt in panels:
        ax.imshow(im)
        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#000000", pad=6)
        ax.set_xlabel(sub_txt, fontsize=9.2, color="#000000", labelpad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#000000")
            sp.set_linewidth(0.9)

    fig.savefig(OUT_FIG, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved publication macrocycle figure -> {OUT_FIG} ({OUT_FIG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
