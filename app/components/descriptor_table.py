"""
descriptor_table.py
-------------------
Clean aligned definition-list view of key oral drug-likeness parameters
(Lipinski Rule of 5, Veber Rule, TPSA, Wildman-Crippen LogP) plus formula
and canonical SMILES for the Properties tab.
"""

from typing import Dict, Any
import html
import streamlit as st

try:
    from app.components.theme import PALETTE, render_html_block
except (ModuleNotFoundError, ImportError):
    from components.theme import PALETTE, render_html_block


def render_descriptor_table(result: Dict[str, Any]) -> None:
    """
    Renders the four oral drug-likeness criteria and structure identifiers
    as an aligned hairline definition list (no cards).
    """
    descriptors = result.get("descriptors", {})
    if not descriptors:
        st.caption("No molecular descriptors calculated.")
        return

    logp = float(descriptors.get("LogP", 0.0))
    tpsa = float(descriptors.get("TPSA", 0.0))
    ro5_violations = int(descriptors.get("Ro5_Violations", 0))
    veber_ok = bool(descriptors.get("Veber_Compliant", 1.0))

    ro5_color = PALETTE["high"] if ro5_violations <= 1 else PALETTE["low"]
    ro5_text = "Compliant (0 violations)" if ro5_violations == 0 else f"{ro5_violations} Violation(s)"

    veber_color = PALETTE["high"] if veber_ok else PALETTE["low"]
    veber_text = "Compliant" if veber_ok else "Violated"

    tpsa_color = PALETTE["high"] if tpsa <= 140.0 else PALETTE["low"]
    tpsa_note = "Within Veber limit (<= 140 Å²)" if tpsa <= 140.0 else "Exceeds Veber limit (> 140 Å²)"

    logp_color = PALETTE["high"] if (-0.4 <= logp <= 5.0) else PALETTE["low"]
    logp_note = "Within typical oral window (-0.4 to 5.0)" if (-0.4 <= logp <= 5.0) else "Outside typical oral window (-0.4 to 5.0)"

    formula = html.escape(str(result.get("molecular_formula", "N/A")))
    can_smiles = html.escape(str(result.get("canonical_smiles", "N/A")))

    deflist_html = (
        '<div class="oap-deflist">'
        '<div class="oap-defrow">'
        '<div class="oap-defkey">Lipinski Rule of 5</div>'
        f'<div class="oap-defval"><strong style="color: {ro5_color};">{ro5_text}</strong>'
        f' <span style="color: {PALETTE["muted"]}; font-size: 0.85rem;">(MW &le; 500, LogP &le; 5, HBD &le; 5, HBA &le; 10)</span></div>'
        '</div>'
        '<div class="oap-defrow">'
        '<div class="oap-defkey">Veber Rule</div>'
        f'<div class="oap-defval"><strong style="color: {veber_color};">{veber_text}</strong>'
        f' <span style="color: {PALETTE["muted"]}; font-size: 0.85rem;">(TPSA &le; 140 &Aring;&sup2;, Rotatable bonds &le; 10)</span></div>'
        '</div>'
        '<div class="oap-defrow">'
        '<div class="oap-defkey">TPSA</div>'
        f'<div class="oap-defval"><span class="oap-num" style="font-family: \'IBM Plex Sans\', sans-serif; font-weight: 600; color: {tpsa_color};">{tpsa:.1f} &Aring;&sup2;</span>'
        f' <span style="color: {PALETTE["muted"]}; font-size: 0.85rem;">&middot; {tpsa_note}</span></div>'
        '</div>'
        '<div class="oap-defrow">'
        '<div class="oap-defkey">Wildman-Crippen LogP</div>'
        f'<div class="oap-defval"><span class="oap-num" style="font-family: \'IBM Plex Sans\', sans-serif; font-weight: 600; color: {logp_color};">{logp:.2f}</span>'
        f' <span style="color: {PALETTE["muted"]}; font-size: 0.85rem;">&middot; {logp_note}</span></div>'
        '</div>'
        '<div class="oap-defrow">'
        '<div class="oap-defkey">Molecular Formula</div>'
        f'<div class="oap-defval">{formula}</div>'
        '</div>'
        '<div class="oap-defrow">'
        '<div class="oap-defkey">Canonical SMILES</div>'
        f'<div class="oap-defval oap-mono">{can_smiles}</div>'
        '</div>'
        '</div>'
    )
    render_html_block(deflist_html)
