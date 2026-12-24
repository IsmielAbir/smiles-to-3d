# smiles-to-3d

Turn a SMILES string, molecular formula, or common compound name into an interactive, energy-optimized 3D structure in the browser.

Enter something like `aspirin`, `C9H8O4`, or `CC(=O)OC1=CC=CC=C1C(=O)O` and get back a rotatable 3D model, molecular formula, weight, and downloadable structure files.

## Features

- Accepts SMILES, molecular formulas, or common names
- Generates 3D conformers with [RDKit](https://www.rdkit.org/) and optimizes geometry with the MMFF94 (or UFF) force field
- Interactive 3D viewer powered by [3Dmol.js](https://3dmol.org/)
- Ships with an offline library of ~10,000 pre-computed molecules (common compounds + a ZINC250k sample), so lookups are instant and no network calls are made

## Tech stack

Flask · RDKit · SQLAlchemy (SQLite) · 3Dmol.js

## Screenshots

![smiles-to-3d screenshot (dark)](https://raw.githubusercontent.com/IsmielAbir/smiles-to-3d/main/image_1_black.PNG)
![smiles-to-3d screenshot (light)](https://raw.githubusercontent.com/IsmielAbir/smiles-to-3d/main/image_1_white.PNG)
