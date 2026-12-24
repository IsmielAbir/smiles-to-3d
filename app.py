import logging
import os
from datetime import datetime

from flask import Flask, jsonify, render_template, request
from rdkit import Chem

import chem
import seed as seed_module
from models import (
    ConversionLog,
    Molecule,
    find_molecule_by_smiles,
    find_molecule_by_text,
    get_session,
    init_db,
    recent_conversions,
    search_molecules,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("smiles3d.app")

app = Flask(__name__)

MAX_INPUT_LENGTH = 300


def _ensure_seeded():
    session = get_session()
    try:
        if session.query(Molecule).count() == 0:
            logger.info("molecule table empty, running seed import...")
            seed_module.seed(session)
    finally:
        session.close()


init_db()
_ensure_seeded()


def _log_conversion(session, raw_input, input_type, resolved_smiles, success, error_message, molecule=None):
    session.add(
        ConversionLog(
            raw_input=raw_input[:500],
            input_type=input_type,
            resolved_smiles=resolved_smiles,
            molecule_id=molecule.id if molecule is not None else None,
            success=success,
            error_message=error_message,
        )
    )
    session.commit()


def _response_from_molecule(mol, raw_input, input_type, cached):
    return {
        "input": raw_input,
        "input_type": input_type,
        "smiles": mol.smiles_canonical,
        "formula": mol.formula,
        "molecular_weight": mol.molecular_weight,
        "num_atoms": mol.num_atoms,
        "optimized_with": mol.optimized_with,
        "molblock": mol.molblock,
        "pdb": mol.pdb,
        "xyz": mol.xyz,
        "inchikey": mol.inchikey,
        "warnings": [w for w in (mol.warnings or "").split("\n") if w],
        "cached": cached,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/optimize", methods=["POST"])
def optimize():
    data = request.get_json(silent=True) or {}
    user_input = (data.get("smiles") or "").strip()
    if not user_input:
        return jsonify({"error": "Please enter a SMILES string, formula, or compound name"}), 400
    if len(user_input) > MAX_INPUT_LENGTH:
        return jsonify({"error": f"Input too long (limit {MAX_INPUT_LENGTH} characters)"}), 400

    session = get_session()
    try:
        def db_lookup(text):
            mol = find_molecule_by_text(session, text)
            return mol.smiles_canonical if mol else None

        try:
            smiles, input_type = chem.resolve_input_to_smiles(user_input, db_lookup=db_lookup)
        except chem.ChemError as exc:
            logger.info("resolution failed for %r: %s", user_input, exc)
            _log_conversion(session, user_input, None, None, False, str(exc))
            return jsonify({"error": str(exc)}), 400

        parsed = Chem.MolFromSmiles(smiles)
        canonical = Chem.MolToSmiles(parsed) if parsed is not None else smiles

        existing = find_molecule_by_smiles(session, canonical)
        if existing is not None:
            existing.use_count += 1
            existing.last_used_at = datetime.utcnow()
            session.commit()
            _log_conversion(session, user_input, input_type, smiles, True, None, molecule=existing)
            return jsonify(_response_from_molecule(existing, user_input, input_type, cached=True))

        try:
            result = chem.build_3d_structure(smiles)
        except chem.ChemError as exc:
            logger.info("3D build failed for %r (%s): %s", user_input, smiles, exc)
            _log_conversion(session, user_input, input_type, smiles, False, str(exc))
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            logger.exception("unexpected error building 3D structure for %r", user_input)
            _log_conversion(session, user_input, input_type, smiles, False, str(exc))
            return jsonify({"error": f"Could not build 3D structure: {exc}"}), 500

        # build_3d_structure may strip salts/counterions, so its canonical
        # SMILES can differ from (and already exist under) the pre-strip
        # `canonical` checked above -- re-check against the form that's
        # actually about to be stored before inserting a new row.
        existing = find_molecule_by_smiles(session, result["canonical_smiles"])
        if existing is not None:
            existing.use_count += 1
            existing.last_used_at = datetime.utcnow()
            session.commit()
            _log_conversion(session, user_input, input_type, smiles, True, None, molecule=existing)
            return jsonify(_response_from_molecule(existing, user_input, input_type, cached=True))

        blocks = chem.mol_to_blocks(result)
        record = Molecule(
            smiles_canonical=result["canonical_smiles"],
            inchikey=result["inchikey"],
            formula=result["formula"],
            molecular_weight=result["molecular_weight"],
            names="",
            source="user",
            num_atoms=result["num_atoms"],
            optimized_with=result["optimized_with"],
            molblock=blocks["molblock"],
            pdb=blocks["pdb"],
            xyz=blocks["xyz"],
            warnings="\n".join(result["warnings"]),
            use_count=1,
        )
        session.add(record)
        session.commit()
        _log_conversion(session, user_input, input_type, smiles, True, None, molecule=record)
        return jsonify(_response_from_molecule(record, user_input, input_type, cached=False))
    finally:
        session.close()


@app.route("/library")
def library():
    query = request.args.get("q", "")
    session = get_session()
    try:
        rows = search_molecules(session, query, limit=25)
        return jsonify({"results": [r.to_search_dict() for r in rows]})
    finally:
        session.close()


@app.route("/history")
def history():
    try:
        limit = min(max(int(request.args.get("limit", 20)), 1), 100)
    except ValueError:
        limit = 20
    session = get_session()
    try:
        rows = recent_conversions(session, limit=limit)
        return jsonify(
            {
                "results": [
                    {
                        "input": r.raw_input,
                        "input_type": r.input_type,
                        "success": r.success,
                        "error": r.error_message,
                        "created_at": r.created_at.isoformat() if r.created_at else None,
                    }
                    for r in rows
                ]
            }
        )
    finally:
        session.close()


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=5001)
