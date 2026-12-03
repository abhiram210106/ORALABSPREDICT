"""
molecular_viewer.py
-------------------
Streamlit component for rendering clean 2D RDKit SVG structures (transparent paper
background) and the cached interactive 3Dmol.js conformer viewer on the Overview page.
"""

from typing import Dict, Any, Optional, Tuple
import re
import streamlit as st
import streamlit.components.v1 as components

from src.preprocessing import validate_smiles
from src.visualization import (
    generate_3d_conformer,
    get_3dmol_html,
    mol_to_2d_svg,
)

try:
    from app.components.theme import render_html_block
except (ModuleNotFoundError, ImportError):
    from components.theme import render_html_block


def make_svg_transparent(svg_text: Optional[str]) -> str:
    """Strips XML headers and opaque white background rects so SVGs sit cleanly on paper."""
    if not svg_text:
        return ""
    cleaned = re.sub(r"<\?xml[^>]*\?>\s*", "", svg_text).strip()
    cleaned = re.sub(
        r"<rect\b[^>]*(?:fill\s*[:=]\s*['\"]?#(?:fff|ffffff)['\"]?|fill\s*:\s*#ffffff)[^>]*/?>",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"(<svg\b[^>]*?)\s+width=['\"][^'\"]+['\"]\s+height=['\"][^'\"]+['\"]",
        r"\1 style='width:100%;max-width:420px;height:auto;display:block;margin:0 auto;'",
        cleaned,
        count=1,
    )
    return cleaned


@st.cache_data(show_spinner=False)
def build_cached_3d_assets(smiles: str) -> Tuple[bool, str, Optional[str], str]:
    """
    Validates SMILES, builds ETKDG + MMFF 3D MolBlock (cached across reruns),
    and renders a transparent 2D SVG fallback.
    """
    is_valid, canonical_smiles, mol = validate_smiles(smiles)
    if not is_valid or mol is None:
        return False, smiles, None, ""
    svg_2d = make_svg_transparent(mol_to_2d_svg(mol, width=400, height=300))
    ok_3d, mol_block, _ = generate_3d_conformer(mol)
    return True, canonical_smiles, (mol_block if ok_3d else None), svg_2d


def render_overview_3d_viewer(smiles: str, height: int = 340) -> None:
    """
    Renders the interactive 3Dmol.js conformer viewer with automatic 2D RDKit SVG fallback
    if 3Dmol.js is unreachable or conformer generation fails.
    """
    _, _, mol_block, fallback_svg = build_cached_3d_assets(smiles)
    viewer_html = get_3dmol_html(
        mol_block=mol_block,
        width="100%",
        height=height,
        fallback_svg=fallback_svg,
    )
    components.html(viewer_html, height=height + 12)
    st.caption("Drag to rotate · Scroll to zoom · Transparent paper ground")


def render_svg_frame(svg_text: Optional[str], height: int = 310, max_width: str = "420px") -> None:
    """Renders an RDKit SVG diagram cleanly on paper background without DOMPurify stripping."""
    cleaned = make_svg_transparent(svg_text)
    if not cleaned:
        return
    cleaned = cleaned.replace("max-width:420px;", f"max-width:{max_width};")
    html_block = f"""
    <!DOCTYPE html>
    <html>
    <head><meta charset="utf-8" /><style>
        html, body {{
            margin: 0;
            padding: 0;
            background: #F6F4EF;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: center;
            width: 100%;
            height: 100%;
        }}
        svg {{ max-width: {max_width}; max-height: {height - 8}px; width: auto; height: auto; display: block; }}
    </style></head>
    <body>{cleaned}</body>
    </html>
    """
    components.html(html_block, height=height)


def render_molecular_viewer(result: Dict[str, Any]) -> None:
    """
    Renders the 2D molecular depiction on a transparent paper ground inside the Properties tab.
    """
    svg_content = result.get("svg_2d")
    if svg_content:
        render_svg_frame(svg_content, height=320, max_width="400px")
    else:
        st.caption("2D molecular depiction could not be generated.")
