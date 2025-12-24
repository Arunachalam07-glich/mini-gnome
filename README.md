# Mini-GNoME 🧠🔬  
*A GNoME-inspired Graph Neural Network for Crystal Energy Prediction*

## Overview
Mini-GNoME is a simplified, research-oriented implementation inspired by
Google DeepMind’s GNoME project. It demonstrates how crystal structures
(CIF files) can be converted into graphs and processed using a
geometry-aware Graph Neural Network to predict relative material stability.

This project focuses on **understanding the full workflow**, not achieving
chemical accuracy.

---

## Key Features
- Reads real `.cif` crystal structure files
- Converts atomic positions into distance-based graphs
- Uses a geometry-aware GNN (NNConv with edge distances)
- Predicts relative energy of crystal structures
- Compares stability between different structures
- Includes uncertainty stabilization and evaluation logic

---

## Project Structure
- `model.py` — Geometry-aware GNN model
- `cif_to_pyg.py` — CIF → PyTorch Geometric graph conversion
- `train.py` — Training on multiple crystal structures
- `predict_from_cif.py` — Energy prediction for a CIF file
- `compare_structures.py` — Stability comparison between structures
- `REPORT.md` — Mini research-style report

---

## How It Works
1. Load a crystal structure from a `.cif` file
2. Build a graph using distance-based neighbor selection
3. Encode distances as edge features
4. Run message passing using a GNN
5. Pool atomic features to predict a single energy value
6. Compare energies to rank material stability

---

## Disclaimer
This project is for **educational and research-learning purposes only**.
Predicted energies are not physically meaningful and should not be used
for real materials discovery.

---

## Inspiration
Inspired by:
- Google DeepMind’s GNoME
- NequIP / e3nn style equivariant models
- Modern materials informatics research
