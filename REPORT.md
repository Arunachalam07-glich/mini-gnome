# Mini-GNoME: A Graph Neural Network for Energy Prediction

## 1. Introduction
The discovery of stable materials is an important problem in materials science.
Recent research such as Google DeepMind’s GNoME has shown that Graph Neural
Networks (GNNs) can be used to predict material properties efficiently.

In this project, a simplified GNoME-inspired model called **Mini-GNoME** was
developed to understand the complete workflow of graph-based materials
prediction.

---

## 2. Problem Statement
Given a material represented as a graph of atoms and their interactions,
the goal is to predict a scalar energy value that correlates with material
stability.

Lower energy values generally indicate more stable structures.

---

## 3. Data Representation
Each material is represented as a graph:
- Nodes represent atoms
- Edges represent interactions between atoms
- Node features represent atomic type

For simplicity, synthetic (fake) crystal data was used to focus on model
architecture and workflow rather than chemistry.

---

## 4. Model Architecture
The Mini-GNoME model is a Graph Neural Network consisting of:
- Two graph convolution layers (GCN)
- Global mean pooling
- A final linear layer for energy prediction

This design follows the same high-level principles as GNoME and NequIP models,
but in a simplified form suitable for CPU execution.

---

## 5. Training Procedure
The model was trained using:
- Mean Squared Error (MSE) loss
- Adam optimizer
- Synthetic crystal graphs generated on the fly

The trained model was saved to disk and reused for inference.

---

## 6. Experiments
Several experiments were conducted:
- Energy prediction for varying numbers of atoms
- Visualization of crystal graphs
- Energy vs number of atoms plots
- Comparison of predicted energy with CSV-based reference data
- Error analysis using MAE and RMSE
- Uncertainty estimation via repeated sampling

---

## 7. Results
The model demonstrated the ability to:
- Learn a consistent energy trend
- Produce reasonable predictions for unseen inputs
- Provide uncertainty estimates
- Achieve measurable error metrics (MAE and RMSE)

Although trained on synthetic data, the workflow closely matches real
materials AI pipelines.

---

## 8. Limitations
- Synthetic data does not represent real chemistry
- No geometric or equivariant features are used
- Energy values are not physically meaningful

These limitations are intentional for learning purposes.

---

## 9. Conclusion
This project successfully demonstrates the end-to-end workflow of a
GNoME-inspired materials AI system, including data handling, model training,
evaluation, visualization, and interpretation.

The project provides a strong foundation for extending the system to real
materials datasets in the future.

---

## 10. Future Work
- Use real GNoME or Materials Project datasets
- Add geometric features and equivariant GNNs
- Train on larger datasets with GPU acceleration
- Extend the system into a web or desktop application
