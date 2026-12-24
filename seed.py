"""One-off / idempotent DB seeding script.

Populates the local molecule library from seed_data.SEED_COMPOUNDS so a fresh
clone of the app has a working offline set of common molecules with 3D
structures already computed. Safe to re-run: existing entries are skipped.

    python seed.py
"""

import logging
import sys

from rdkit import Chem

from chem import ChemError, build_3d_structure, mol_to_blocks
from models import Molecule, find_molecule_by_smiles, get_session, init_db
from seed_data import SEED_COMPOUNDS

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("smiles3d.seed")


def seed(session=None):
    init_db()
    own_session = session is None
    session = session or get_session()
    added = 0
    skipped = 0
    failed = 0

    try:
        for name, smiles in SEED_COMPOUNDS:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                logger.warning("skip %r: RDKit could not parse %r", name, smiles)
                failed += 1
                continue
            canonical = Chem.MolToSmiles(mol)

            existing = find_molecule_by_smiles(session, canonical)
            if existing is not None:
                existing.add_name(name)
                skipped += 1
                continue

            try:
                result = build_3d_structure(smiles)
            except ChemError as exc:
                logger.warning("skip %r: %s", name, exc)
                failed += 1
                continue
            except Exception:
                logger.exception("skip %r: unexpected error building 3D structure", name)
                failed += 1
                continue

            # build_3d_structure may strip salts/counterions, so its canonical
            # SMILES can differ from (and collide with an existing row keyed
            # by) the pre-strip `canonical` checked above -- re-check here
            # against the form that's actually about to be stored.
            existing = find_molecule_by_smiles(session, result["canonical_smiles"])
            if existing is not None:
                existing.add_name(name)
                skipped += 1
                continue

            blocks = mol_to_blocks(result)
            record = Molecule(
                smiles_canonical=result["canonical_smiles"],
                inchikey=result["inchikey"],
                formula=result["formula"],
                molecular_weight=result["molecular_weight"],
                names=name,
                source="seed",
                num_atoms=result["num_atoms"],
                optimized_with=result["optimized_with"],
                molblock=blocks["molblock"],
                pdb=blocks["pdb"],
                xyz=blocks["xyz"],
                warnings="\n".join(result["warnings"]),
                use_count=0,
            )
            session.add(record)
            session.commit()
            added += 1
            logger.info("seeded %-30s %s", name, result["formula"])

        logger.info("done: %d added, %d already present, %d failed", added, skipped, failed)
        return added, skipped, failed
    finally:
        if own_session:
            session.close()


if __name__ == "__main__":
    added, skipped, failed = seed()
    sys.exit(0 if failed == 0 else 1)
