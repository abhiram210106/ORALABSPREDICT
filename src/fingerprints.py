"""
fingerprints.py
---------------
Generation of molecular fingerprints (Morgan/ECFP, MACCS keys, RDKit topological)
for machine learning representation in OralAbsPredict.
"""

from typing import Union, Dict, List, Optional, Tuple, Any
import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem import rdMolDescriptors
from src.preprocessing import validate_smiles


def calculate_morgan_fingerprint(
    mol_or_smiles: Union[str, Chem.Mol],
    radius: int = 2,
    n_bits: int = 512,
    use_features: bool = False
) -> np.ndarray:
    """
    Computes Morgan circular fingerprint (ECFP/FCFP equivalent) as a deterministic NumPy array.

    Parameters
    ----------
    mol_or_smiles : Union[str, Chem.Mol]
        SMILES string or RDKit Mol object.
    radius : int, default 2
        Fingerprint radius (radius=2 corresponds to ECFP4 diameter 4).
    n_bits : int, default 512
        Length of bit vector.
    use_features : bool, default False
        If True, computes FCFP (pharmacophoric features) instead of ECFP.

    Returns
    -------
    np.ndarray
        1D binary NumPy array of shape (n_bits,).
    """
    if isinstance(mol_or_smiles, str):
        is_valid, _, mol = validate_smiles(mol_or_smiles)
        if not is_valid or mol is None:
            raise ValueError(f"Invalid SMILES string: {mol_or_smiles}")
    else:
        mol = mol_or_smiles

    if mol is None:
        raise ValueError("Cannot calculate fingerprints for None molecule")

    try:
        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius,
            fpSize=n_bits,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen() if use_features else None
        )
        fp_bits = gen.GetFingerprint(mol)
        arr = np.zeros((n_bits,), dtype=np.int8)
        for bit in fp_bits.GetOnBits():
            arr[bit] = 1
        return arr
    except Exception:
        # Fallback to rdMolDescriptors if generator unavailable
        bit_vect = rdMolDescriptors.GetMorganFingerprintAsBitVect(
            mol,
            radius=radius,
            nBits=n_bits,
            useFeatures=use_features
        )
        arr = np.zeros((n_bits,), dtype=np.int8)
        for on_bit in bit_vect.GetOnBits():
            arr[on_bit] = 1
        return arr


def calculate_maccs_keys(mol_or_smiles: Union[str, Chem.Mol]) -> np.ndarray:
    """
    Computes 166-bit MACCS structural keys.

    Parameters
    ----------
    mol_or_smiles : Union[str, Chem.Mol]
        SMILES string or RDKit Mol object.

    Returns
    -------
    np.ndarray
        1D binary NumPy array of shape (166,).
    """
    if isinstance(mol_or_smiles, str):
        is_valid, _, mol = validate_smiles(mol_or_smiles)
        if not is_valid or mol is None:
            raise ValueError(f"Invalid SMILES string: {mol_or_smiles}")
    else:
        mol = mol_or_smiles

    if mol is None:
        raise ValueError("Cannot calculate MACCS keys for None molecule")

    maccs_vect = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros((166,), dtype=np.int8)
    for bit in maccs_vect.GetOnBits():
        if bit < 166:
            arr[bit] = 1
    return arr


def get_morgan_bit_info(
    mol_or_smiles: Union[str, Chem.Mol],
    radius: int = 2,
    n_bits: int = 512
) -> Tuple[np.ndarray, Dict[int, List[Tuple[int, int]]]]:
    """
    Computes Morgan fingerprint and extracts atom environment bit information
    mapping each 'on' bit to (atom_index, radius).
    Useful for local SHAP substructure interpretation.

    Parameters
    ----------
    mol_or_smiles : Union[str, Chem.Mol]
        SMILES string or RDKit Mol.
    radius : int
        Radius of circular environment.
    n_bits : int
        Number of bits.

    Returns
    -------
    Tuple[np.ndarray, Dict[int, List[Tuple[int, int]]]]
        (fingerprint_array, bit_info_dict)
    """
    if isinstance(mol_or_smiles, str):
        is_valid, _, mol = validate_smiles(mol_or_smiles)
        if not is_valid or mol is None:
            raise ValueError(f"Invalid SMILES: {mol_or_smiles}")
    else:
        mol = mol_or_smiles

    bit_info: Dict[int, List[Tuple[int, int]]] = {}
    try:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.CollectBitInfoMap()
        fp_bits = gen.GetFingerprint(mol, additionalOutput=ao)
        arr = np.zeros((n_bits,), dtype=np.int8)
        for on_bit in fp_bits.GetOnBits():
            arr[on_bit] = 1
        bit_info = {
            int(bit): [(int(atom_idx), int(rad)) for atom_idx, rad in envs]
            for bit, envs in ao.GetBitInfoMap().items()
        }
        return arr, bit_info
    except Exception:
        raw_info: Dict[int, List[Tuple[int, int]]] = {}
        bit_vect = rdMolDescriptors.GetMorganFingerprintAsBitVect(
            mol,
            radius=radius,
            nBits=n_bits,
            bitInfo=raw_info
        )
        arr = np.zeros((n_bits,), dtype=np.int8)
        for on_bit in bit_vect.GetOnBits():
            arr[on_bit] = 1
        bit_info = {
            int(bit): [(int(atom_idx), int(rad)) for atom_idx, rad in envs]
            for bit, envs in raw_info.items()
        }
        return arr, bit_info


def _describe_fragment(
    mol: Chem.Mol,
    atom_indices: List[int],
    bond_indices: List[int],
    radius: int,
    fragment_smiles: str,
) -> str:
    """
    Derives a deterministic, chemically grounded motif label from the mapped
    RDKit atoms and bonds of a Morgan circular environment.
    """
    atoms = [mol.GetAtomWithIdx(idx) for idx in atom_indices]
    bonds = [mol.GetBondWithIdx(idx) for idx in bond_indices]

    symbols = {atom.GetSymbol() for atom in atoms}
    has_aromatic = any(atom.GetIsAromatic() for atom in atoms)
    has_double_co = any(
        bond.GetBondType() == Chem.BondType.DOUBLE
        and {bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol()} == {"C", "O"}
        for bond in bonds
    )
    has_nitrogen = "N" in symbols
    has_oxygen = "O" in symbols
    halogens = sorted(sym for sym in symbols if sym in {"F", "Cl", "Br", "I"})

    motifs: List[str] = []
    if has_double_co and has_nitrogen:
        motifs.append("Amide / carbonyl-nitrogen motif")
    elif has_double_co and has_oxygen:
        has_single_oh_or_ester = any(
            bond.GetBondType() == Chem.BondType.SINGLE
            and {bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol()} == {"C", "O"}
            and (
                (bond.GetBeginAtom().GetSymbol() == "O" and bond.GetBeginAtom().GetTotalNumHs() > 0)
                or (bond.GetEndAtom().GetSymbol() == "O" and bond.GetEndAtom().GetTotalNumHs() > 0)
            )
            for bond in bonds
        )
        motifs.append("Carboxylic / ester-like motif" if has_single_oh_or_ester else "Carbonyl motif")
    elif has_oxygen and any(atom.GetSymbol() == "O" and atom.GetTotalNumHs() > 0 for atom in atoms):
        motifs.append("Phenolic hydroxyl motif" if has_aromatic else "Hydroxyl motif")
    elif has_oxygen:
        motifs.append("Oxygen-containing motif")

    if has_nitrogen and not (has_double_co and has_nitrogen):
        motifs.append("Nitrogen / amine motif" if not has_aromatic else "Aromatic / aryl-nitrogen motif")
    if halogens:
        motifs.append(f"Halogenated ({'/'.join(halogens)}) motif")
    if "S" in symbols:
        motifs.append("Sulfur-containing motif")

    if not motifs:
        if has_aromatic:
            motifs.append("Aromatic ring fragment")
        elif radius == 0 and len(atoms) == 1:
            motifs.append(f"Single {atoms[0].GetSymbol()} atom environment")
        else:
            motifs.append("Aliphatic hydrocarbon fragment")

    label = "; ".join(motifs[:2])
    return f"{label} ({fragment_smiles}, r={radius})"


def map_morgan_bit_to_substructure(
    mol_or_smiles: Union[str, Chem.Mol],
    bit_id: int,
    radius: int = 2,
    n_bits: int = 512,
    bit_info: Optional[Dict[int, List[Tuple[int, int]]]] = None,
) -> Dict[str, Any]:
    """
    Maps a Morgan fingerprint bit index to the corresponding atoms, bonds,
    canonical fragment SMILES, and motif description on the input molecule.

    Handles invalid SMILES and bits that cannot be mapped gracefully without raising.
    """
    try:
        bit_idx = int(bit_id)
    except (TypeError, ValueError):
        return {
            "bit_id": bit_id,
            "mapped": False,
            "reason": "Invalid Morgan bit identifier.",
            "atoms": [],
            "bonds": [],
            "center_atoms": [],
            "occurrences": [],
            "fragment_smiles": None,
            "description": f"Unmapped Morgan bit ({bit_id})",
        }

    if isinstance(mol_or_smiles, str):
        is_valid, _, mol = validate_smiles(mol_or_smiles)
        if not is_valid or mol is None:
            return {
                "bit_id": bit_idx,
                "mapped": False,
                "reason": "Invalid or unparseable SMILES string.",
                "atoms": [],
                "bonds": [],
                "center_atoms": [],
                "occurrences": [],
                "fragment_smiles": None,
                "description": f"Invalid SMILES for Bit {bit_idx}",
            }
    else:
        mol = mol_or_smiles

    if mol is None:
        return {
            "bit_id": bit_idx,
            "mapped": False,
            "reason": "Molecule is None.",
            "atoms": [],
            "bonds": [],
            "center_atoms": [],
            "occurrences": [],
            "fragment_smiles": None,
            "description": f"Unmapped Morgan Bit {bit_idx}",
        }

    if bit_idx < 0 or bit_idx >= n_bits:
        return {
            "bit_id": bit_idx,
            "mapped": False,
            "reason": f"Bit index {bit_idx} is outside 0..{n_bits - 1}.",
            "atoms": [],
            "bonds": [],
            "center_atoms": [],
            "occurrences": [],
            "fragment_smiles": None,
            "description": f"Out-of-range Morgan Bit {bit_idx}",
        }

    if bit_info is None:
        _, bit_info = get_morgan_bit_info(mol, radius=radius, n_bits=n_bits)

    envs = bit_info.get(bit_idx)
    if not envs:
        return {
            "bit_id": bit_idx,
            "mapped": False,
            "reason": "Substructure not present in this molecule (bit value = 0) or cannot be mapped.",
            "atoms": [],
            "bonds": [],
            "center_atoms": [],
            "occurrences": [],
            "fragment_smiles": None,
            "description": f"Absent motif (Bit {bit_idx})",
        }

    all_atoms = set()
    all_bonds = set()
    center_atoms = set()
    occurrences: List[Dict[str, Any]] = []

    for center_atom_idx, env_radius in envs:
        center_idx = int(center_atom_idx)
        rad = int(env_radius)
        if center_idx < 0 or center_idx >= mol.GetNumAtoms():
            continue

        if rad == 0:
            env_bonds: List[int] = []
            env_atoms = [center_idx]
        else:
            env_bonds = [int(b) for b in Chem.FindAtomEnvironmentOfRadiusN(mol, rad, center_idx)]
            atom_set = {center_idx}
            for b_idx in env_bonds:
                bond = mol.GetBondWithIdx(b_idx)
                atom_set.add(int(bond.GetBeginAtomIdx()))
                atom_set.add(int(bond.GetEndAtomIdx()))
            env_atoms = sorted(atom_set)

        try:
            frag_smiles = Chem.MolFragmentToSmiles(
                mol,
                atomsToUse=env_atoms,
                bondsToUse=env_bonds if env_bonds else None,
                canonical=True,
            )
        except Exception:
            frag_smiles = mol.GetAtomWithIdx(center_idx).GetSymbol()

        all_atoms.update(env_atoms)
        all_bonds.update(env_bonds)
        center_atoms.add(center_idx)
        occurrences.append({
            "center_atom": center_idx,
            "radius": rad,
            "atoms": env_atoms,
            "bonds": env_bonds,
            "fragment_smiles": frag_smiles,
        })

    if not occurrences:
        return {
            "bit_id": bit_idx,
            "mapped": False,
            "reason": "Fingerprint bit could not be mapped to valid molecule atoms.",
            "atoms": [],
            "bonds": [],
            "center_atoms": [],
            "occurrences": [],
            "fragment_smiles": None,
            "description": f"Unmapped motif (Bit {bit_idx})",
        }

    primary = occurrences[0]
    distinct_frags = list(dict.fromkeys(occ["fragment_smiles"] for occ in occurrences if occ.get("fragment_smiles")))
    distinct_envs = list(dict.fromkeys((occ.get("fragment_smiles"), occ.get("radius")) for occ in occurrences))
    has_collision = len(distinct_envs) > 1

    if has_collision:
        joined = ", ".join(distinct_frags) if distinct_frags else str(primary["fragment_smiles"])
        description = f"atom-environment bit (may include collisions) [{joined}]"
    else:
        description = _describe_fragment(
            mol=mol,
            atom_indices=primary["atoms"],
            bond_indices=primary["bonds"],
            radius=primary["radius"],
            fragment_smiles=primary["fragment_smiles"],
        )

    return {
        "bit_id": bit_idx,
        "mapped": True,
        "reason": None,
        "atoms": sorted(all_atoms),
        "bonds": sorted(all_bonds),
        "center_atoms": sorted(center_atoms),
        "occurrences": occurrences,
        "fragment_smiles": primary["fragment_smiles"],
        "fragment_variants": distinct_frags,
        "collision": has_collision,
        "description": description,
    }
