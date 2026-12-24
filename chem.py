import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, SaltRemover, rdMolDescriptors

# RDKit's C++ backend logs noisy per-atom force-field warnings (e.g. "UFFTYPER:
# Unrecognized atom type") straight to stderr outside Python's logging system;
# these are expected whenever we hit the exotic-atom fallback path below, so
# silence them rather than letting them spam the server's logs.
RDLogger.DisableLog("rdApp.*")

logger = logging.getLogger("smiles3d.chem")

MAX_HEAVY_ATOMS = 300
EMBED_TIMEOUT_SECONDS = 20
_executor = ThreadPoolExecutor(max_workers=4)
_salt_remover = SaltRemover.SaltRemover()


class ChemError(ValueError):
    """User-facing chemistry error (bad input, too large, timed out, etc.)."""


# --------------------------------------------------------------------------
# Name / formula resolution (offline, against the local seeded library only)
# --------------------------------------------------------------------------

def resolve_input_to_smiles(user_input, db_lookup=None):
    """Resolve raw user text to a SMILES string.

    db_lookup, if given, is a callable(text) -> smiles|None that looks up the
    local molecule library (seeded names/formulas, or anything looked up
    before). There is no network fallback: names/formulas not already in the
    library are reported as unresolvable.
    """
    user_input = user_input.strip()

    if Chem.MolFromSmiles(user_input) is not None:
        return user_input, "smiles"

    if db_lookup is not None:
        cached = db_lookup(user_input)
        if cached is not None:
            return cached, "cache"

    raise ChemError(
        f'Could not interpret "{user_input}" as a SMILES string, or find it by that '
        "formula/name in the local library"
    )


# --------------------------------------------------------------------------
# 3D structure generation
# --------------------------------------------------------------------------

def _sanitize_mol(smiles):
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ChemError("Could not parse that SMILES string")
    try:
        Chem.SanitizeMol(mol)
    except Chem.rdchem.AtomValenceException as exc:
        raise ChemError(f"Invalid valence in structure: {exc}") from exc
    except Chem.rdchem.KekulizeException as exc:
        raise ChemError(f"Could not kekulize aromatic ring(s): {exc}") from exc
    except Chem.rdchem.MolSanitizeException as exc:
        raise ChemError(f"Could not sanitize structure: {exc}") from exc
    return mol


def _handle_fragments(mol):
    """Resolve disconnected components (salts, mixtures, dot-disconnected
    coordination complexes) to a single structure to embed in 3D.

    Uses RDKit's recognized-counterion list (SaltRemover) rather than a naive
    "keep the largest fragment" heuristic, because the latter mishandles
    coordination/organometallic compounds that are legitimately written as
    several disconnected pieces (e.g. ferrocene's two cyclopentadienyl rings
    plus Fe2+, or cisplatin's Pt complex plus ammine ligands) -- for those,
    every fragment is part of "the molecule" and must be kept.
    """
    orig_frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(orig_frags) <= 1:
        return mol, None
    num_frags = len(orig_frags)

    # Only use StripMolWithDeleted's returned mol, not its `deleted` list -- that
    # list represents matched SMARTS patterns (sometimes as dummy query atoms),
    # not literal per-fragment identities, so it's unreliable for messaging.
    stripped, _ = _salt_remover.StripMolWithDeleted(mol)
    stripped_frags = (
        Chem.GetMolFrags(stripped, asMols=True, sanitizeFrags=True)
        if stripped.GetNumAtoms()
        else ()
    )

    if len(stripped_frags) == 1:
        orig_counts = Counter(Chem.MolToSmiles(f) for f in orig_frags)
        stripped_counts = Counter(Chem.MolToSmiles(f) for f in stripped_frags)
        removed = sorted((orig_counts - stripped_counts).elements())
        removed_desc = ", ".join(removed) if removed else "ion(s)"
        warning = (
            f"Removed {len(removed) or num_frags - 1} recognized counterion/salt "
            f"fragment(s) ({removed_desc}); showing the remaining parent structure."
        )
        return stripped_frags[0], warning

    # Either nothing was recognized as a strippable salt, or stripping would
    # remove every fragment (e.g. a simple binary salt like NaCl, where
    # neither ion is a "parent"). Keep all fragments rather than silently
    # discarding atoms or embedding an empty molecule.
    warning = (
        f"Input had {num_frags} disconnected components (salt, mixture, or a "
        f"coordination complex written with dot-disconnected ligands); all "
        f"components are kept, but no bonds are implied between them."
    )
    return mol, warning


def _num_conformers_for(num_heavy_atoms):
    if num_heavy_atoms <= 20:
        return 20
    if num_heavy_atoms <= 60:
        return 10
    if num_heavy_atoms <= 150:
        return 5
    return 2


def _embed_and_optimize(mol_h, num_confs):
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.enforceChirality = True
    params.numThreads = 0

    conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))
    if not conf_ids:
        params.useRandomCoords = True
        conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))
    if not conf_ids:
        raise ChemError("Could not generate a 3D conformer for this molecule")

    has_mmff = AllChem.MMFFHasAllMoleculeParams(mol_h)
    has_uff = AllChem.UFFHasAllMoleculeParams(mol_h)

    energies = {}
    if has_mmff:
        optimized_with = "MMFF94"
        results = AllChem.MMFFOptimizeMoleculeConfs(mol_h, maxIters=2000, numThreads=0)
        for conf_id, (converged, energy) in zip(conf_ids, results):
            energies[conf_id] = energy
    elif has_uff:
        optimized_with = "UFF"
        results = AllChem.UFFOptimizeMoleculeConfs(mol_h, maxIters=2000, numThreads=0)
        for conf_id, (converged, energy) in zip(conf_ids, results):
            energies[conf_id] = energy
    else:
        optimized_with = "none (force field lacks parameters for this molecule)"
        for conf_id in conf_ids:
            energies[conf_id] = 0.0

    best_conf_id = min(energies, key=energies.get)
    return best_conf_id, optimized_with


def build_3d_structure(smiles):
    mol = _sanitize_mol(smiles)

    mol, fragment_warning = _handle_fragments(mol)
    warnings = [fragment_warning] if fragment_warning else []

    heavy_atoms = mol.GetNumHeavyAtoms()
    if heavy_atoms == 0:
        raise ChemError("This structure has no atoms to embed")
    if heavy_atoms > MAX_HEAVY_ATOMS:
        raise ChemError(
            f"Molecule too large to embed interactively ({heavy_atoms} heavy atoms, "
            f"limit {MAX_HEAVY_ATOMS})"
        )

    mol_h = Chem.AddHs(mol)
    num_confs = _num_conformers_for(heavy_atoms)

    future = _executor.submit(_embed_and_optimize, mol_h, num_confs)
    try:
        best_conf_id, optimized_with = future.result(timeout=EMBED_TIMEOUT_SECONDS)
    except FutureTimeoutError as exc:
        raise ChemError(
            f"3D generation timed out after {EMBED_TIMEOUT_SECONDS}s for this molecule"
        ) from exc

    if optimized_with.startswith("none"):
        warnings.append(
            "No force field (MMFF94 or UFF) has parameters for one or more atoms in this "
            "molecule - showing raw distance-geometry coordinates, not energy-optimized."
        )

    Chem.AssignStereochemistryFrom3D(mol_h, confId=best_conf_id)

    # Keep only the best conformer so downstream exports (molblock/pdb/xyz) are unambiguous.
    best_conf = mol_h.GetConformer(best_conf_id)
    for conf_id in [c.GetId() for c in mol_h.GetConformers()]:
        if conf_id != best_conf_id:
            mol_h.RemoveConformer(conf_id)

    try:
        inchikey = Chem.MolToInchiKey(mol_h) or None
    except Exception:
        inchikey = None

    return {
        "mol": mol_h,
        "conf_id": best_conf.GetId(),
        "optimized_with": optimized_with,
        "warnings": warnings,
        "formula": rdMolDescriptors.CalcMolFormula(mol_h),
        "molecular_weight": round(Descriptors.MolWt(mol_h), 2),
        "num_atoms": mol_h.GetNumAtoms(),
        "inchikey": inchikey,
        "canonical_smiles": Chem.MolToSmiles(mol),
    }


def mol_to_blocks(result):
    mol_h = result["mol"]
    conf_id = result["conf_id"]
    return {
        "molblock": Chem.MolToMolBlock(mol_h, confId=conf_id),
        "pdb": Chem.MolToPDBBlock(mol_h, confId=conf_id),
        "xyz": Chem.MolToXYZBlock(mol_h, confId=conf_id),
    }
