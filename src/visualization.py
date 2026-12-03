"""
visualization.py
----------------
2D molecular rendering and 3D conformer generation with robust error handling
for OralAbsPredict.
"""

from typing import Optional, Tuple, List, Dict, Any, Union
import base64
from io import BytesIO
from PIL import Image

from rdkit import Chem
from rdkit.Chem import AllChem

# Robust import for headless Linux servers (Streamlit Cloud, Docker) where libGL might be missing
try:
    from rdkit.Chem import Draw
    from rdkit.Chem.Draw import rdMolDraw2D
    HAS_DRAW = True
except (ImportError, Exception):
    Draw = None
    rdMolDraw2D = None
    HAS_DRAW = False


def mol_to_2d_svg(
    mol: Chem.Mol,
    width: int = 400,
    height: int = 300,
    highlight_atoms: Optional[list] = None,
    highlight_bonds: Optional[list] = None,
    highlight_atom_colors: Optional[Dict[int, Tuple[float, float, float]]] = None,
    highlight_bond_colors: Optional[Dict[int, Tuple[float, float, float]]] = None,
) -> str:
    """
    Renders an RDKit Mol to a clean, scalable SVG string with optional atom and bond highlighting.
    Gracefully falls back to SVG formula representation if graphics libraries are missing.

    Parameters
    ----------
    mol : Chem.Mol
        RDKit molecule object.
    width : int
        Width of SVG canvas.
    height : int
        Height of SVG canvas.
    highlight_atoms : Optional[list]
        List of atom indices to highlight.

    Returns
    -------
    str
        SVG XML markup string.
    """
    if not HAS_DRAW or rdMolDraw2D is None:
        try:
            formula = Chem.rdMolDescriptors.CalcMolFormula(mol) if mol else "Molecule"
            num_atoms = mol.GetNumAtoms() if mol else 0
        except Exception:
            formula = "Molecule"
            num_atoms = 0
        return (
            f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background: rgba(30, 41, 59, 0.4); border-radius: 8px;">'
            f'<rect width="100%" height="100%" fill="none"/>'
            f'<text x="50%" y="45%" text-anchor="middle" fill="#38bdf8" font-family="sans-serif" font-size="18" font-weight="bold">{formula}</text>'
            f'<text x="50%" y="60%" text-anchor="middle" fill="#94a3b8" font-family="sans-serif" font-size="12">{num_atoms} Atoms | 2D Depiction</text>'
            f'</svg>'
        )

    try:
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        opts = drawer.drawOptions()
        opts.clearBackground = True
        opts.bondLineWidth = 2

        # Compute 2D coordinates if not already present
        if not mol.GetNumConformers():
            AllChem.Compute2DCoords(mol)

        if highlight_atoms or highlight_bonds:
            draw_kwargs: Dict[str, Any] = {
                "highlightAtoms": list(highlight_atoms) if highlight_atoms else [],
                "highlightBonds": list(highlight_bonds) if highlight_bonds else [],
            }
            if highlight_atom_colors:
                draw_kwargs["highlightAtomColors"] = highlight_atom_colors
            if highlight_bond_colors:
                draw_kwargs["highlightBondColors"] = highlight_bond_colors
            drawer.DrawMolecule(mol, **draw_kwargs)
        else:
            drawer.DrawMolecule(mol)

        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        return svg
    except Exception as e:
        # Fallback to minimal SVG text message
        return (
            f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">'
            f'<text x="50%" y="50%" text-anchor="middle" fill="#888">2D Structure Error: {str(e)}</text>'
            f'</svg>'
        )


def draw_morgan_bit_svg(
    mol: Chem.Mol,
    bit_id: int,
    bit_info: Dict[int, List[Tuple[int, int]]],
) -> Optional[str]:
    """
    Renders the isolated chemical substructure corresponding to a Morgan fingerprint bit as SVG.
    Returns None if the bit is absent or drawing is unavailable.
    """
    if not HAS_DRAW or Draw is None or mol is None or bit_id not in bit_info:
        return None
    try:
        svg = Draw.DrawMorganBit(mol, int(bit_id), bit_info, useSVG=True)
        return str(svg) if svg else None
    except Exception:
        return None


def highlight_substructures_svg(
    mol_or_smiles: Union[str, Chem.Mol],
    substructures: List[Dict[str, Any]],
    width: int = 420,
    height: int = 320,
) -> Optional[str]:
    """
    Highlights one or more mapped substructures directly on the input molecule SVG.
    Positive SHAP contributors are highlighted in green; negative contributors in rose/red.
    """
    if isinstance(mol_or_smiles, str):
        from src.preprocessing import validate_smiles
        is_valid, _, mol = validate_smiles(mol_or_smiles)
        if not is_valid or mol is None:
            return None
    else:
        mol = mol_or_smiles

    if mol is None:
        return None

    pos_color = (0.20, 0.83, 0.55)
    neg_color = (0.96, 0.36, 0.46)
    neutral_color = (0.38, 0.74, 0.98)

    atom_colors: Dict[int, Tuple[float, float, float]] = {}
    atom_priority: Dict[int, float] = {}
    bond_colors: Dict[int, Tuple[float, float, float]] = {}
    bond_priority: Dict[int, float] = {}

    for sub in substructures:
        if not sub.get("mapped"):
            continue
        shap_val = sub.get("shap_value")
        magnitude = abs(float(shap_val)) if shap_val is not None else 0.0
        if shap_val is None:
            color = neutral_color
        elif float(shap_val) >= 0:
            color = pos_color
        else:
            color = neg_color

        for a_idx in sub.get("atoms", []):
            if a_idx not in atom_priority or magnitude >= atom_priority[a_idx]:
                atom_colors[a_idx] = color
                atom_priority[a_idx] = magnitude

        for b_idx in sub.get("bonds", []):
            if b_idx not in bond_priority or magnitude >= bond_priority[b_idx]:
                bond_colors[b_idx] = color
                bond_priority[b_idx] = magnitude

    return mol_to_2d_svg(
        mol,
        width=width,
        height=height,
        highlight_atoms=sorted(atom_colors.keys()),
        highlight_bonds=sorted(bond_colors.keys()),
        highlight_atom_colors=atom_colors,
        highlight_bond_colors=bond_colors,
    )


def mol_to_2d_png(
    mol: Chem.Mol,
    width: int = 400,
    height: int = 300
) -> Optional[Image.Image]:
    """
    Renders an RDKit Mol to a PIL PNG Image.

    Parameters
    ----------
    mol : Chem.Mol
        RDKit molecule object.
    width : int
        Width of image.
    height : int
        Height of image.

    Returns
    -------
    Optional[Image.Image]
        PIL Image or None if rendering fails.
    """
    if not HAS_DRAW or Draw is None:
        return None

    try:
        if not mol.GetNumConformers():
            AllChem.Compute2DCoords(mol)
        img = Draw.MolToImage(mol, size=(width, height))
        return img
    except Exception:
        return None


def mol_to_base64_png(mol: Chem.Mol, width: int = 400, height: int = 300) -> str:
    """
    Renders an RDKit Mol to a base64 encoded data URI for direct HTML display.
    """
    img = mol_to_2d_png(mol, width, height)
    if img is None:
        return ""
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_b64 = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_b64}"


def generate_3d_conformer(
    mol: Chem.Mol,
    max_iters: int = 200,
    random_seed: int = 42
) -> Tuple[bool, Optional[str], Optional[Chem.Mol]]:
    """
    Generates a 3D conformer for an RDKit Mol using ETKDG and MMFF/UFF optimization.
    Never crashes on failure; returns gracefully.

    Parameters
    ----------
    mol : Chem.Mol
        RDKit molecule object.
    max_iters : int, default 200
        Maximum optimization iterations.
    random_seed : int, default 42
        Reproducibility seed.

    Returns
    -------
    Tuple[bool, Optional[str], Optional[Chem.Mol]]
        (success, mol_block_3d, mol_with_conformer)
    """
    try:
        # Add hydrogens for accurate 3D geometry
        mol_h = Chem.AddHs(mol)

        # ETKDG v3 conformer generation
        params = AllChem.ETKDGv3()
        params.randomSeed = int(random_seed)

        embed_res = AllChem.EmbedMolecule(mol_h, params)
        if embed_res < 0:
            # Fallback to standard random coordinates embedding
            embed_res = AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=random_seed)

        if embed_res < 0:
            return False, None, None

        # Force-field optimization: try MMFF94, fallback to UFF
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol_h):
                AllChem.MMFFOptimizeMolecule(mol_h, maxIters=max_iters)
            else:
                AllChem.UFFOptimizeMolecule(mol_h, maxIters=max_iters)
        except Exception:
            pass  # Keep unoptimized conformer if forcefield fails

        # Generate 3D MolBlock (V2000 format)
        mol_block = Chem.MolToMolBlock(mol_h)
        return True, mol_block, mol_h

    except Exception:
        return False, None, None


def get_3dmol_html(mol_block: Optional[str], width: str = "100%", height: int = 350) -> str:
    """
    Generates standalone HTML with 3Dmol.js to render an interactive 3D molecule
    with rotate, zoom, and stick/cartoon representations.

    Parameters
    ----------
    mol_block : Optional[str]
        V2000 MolBlock string.
    width : str
        CSS width.
    height : int
        Height in pixels.

    Returns
    -------
    str
        HTML string with embedded 3Dmol.js viewer.
    """
    if not mol_block:
        return (
            f'<div style="width: {width}; height: {height}px; background: #0f172a; '
            f'display: flex; align-items: center; justify-content: center; '
            f'border-radius: 12px; color: #94a3b8; border: 1px dashed #334155;">'
            f'<span>3D Conformer not available for this structure</span></div>'
        )

    # Clean mol_block for JS string literal
    escaped_block = mol_block.replace("\\", "\\\\").replace("`", "\\`").replace("$", "\\$")

    html = f"""
    <div id="container-3dmol" style="width: {width}; height: {height}px; position: relative; border-radius: 12px; overflow: hidden; background: #0b1120; border: 1px solid #1e293b;">
        <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
        <div id="mol-viewer" style="width: 100%; height: 100%;"></div>
        <script>
            (function() {{
                try {{
                    let element = document.getElementById('mol-viewer');
                    let config = {{ backgroundColor: '#0b1120' }};
                    let viewer = $3Dmol.createViewer(element, config);
                    let molData = `{escaped_block}`;
                    viewer.addModel(molData, "mol");
                    viewer.setStyle({{}}, {{
                        stick: {{ radius: 0.15, colorscheme: 'Jmol' }},
                        sphere: {{ scale: 0.25, colorscheme: 'Jmol' }}
                    }});
                    viewer.zoomTo();
                    viewer.render();
                    viewer.spin(true);
                }} catch (e) {{
                    console.error("3Dmol render error:", e);
                }}
            }})();
        </script>
    </div>
    """
    return html
