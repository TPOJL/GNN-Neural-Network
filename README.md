# GNN-Neural-Network

Graph Neural Networks (GNN) project designed for the full **5/5 points** scope: training, evaluating, and comparing GNN architectures across both a **non-physics graph problem** and a **physics-based dynamical simulation problem**.

---

## Assignment Objectives (5/5 pts)

> *Wytrenuj prostą grafową sieć neuronową na wybranym przez siebie zbiorze danych. Zaprezentuj — wyświetl w kodzie przykłady i statystyki danych, architekturę sieci i uzyskane wyniki. Poeksperymentuj z architekturą sieci — różną liczbą warstw sieci, funkcjami agregacji itp. (3–4 konfiguracje). Sprawdzane też będzie zrozumienie sposobu działania GNN.*
>
> - **3 pkt:** zbiór danych niezwiązany z fizyką (np. problem rekomendacji filmów)
> - **5 pkt (cel projektu):** DODATKOWO problem związany z fizyką

### Deliverables Checklist

- [x] **Part 1 — Non-Physics GNN (3 pts):** End-to-end heterogeneous bipartite GNN for Movie Recommendation on MovieLens Latest Small ([01_movie_recommendation_gnn.ipynb](notebooks/01_movie_recommendation_gnn.ipynb)).
- [ ] **Part 2 — Physics GNN (+2 pts → 5 pts):** End-to-end message-passing GNN for a physics problem (interacting particle / spring-mass / N-body dynamics using relative-coordinate Encode–Process–Decode message passing inspired by GNS & MeshGraphNets).
- [x] **Data Exploration in Code (Part 1):** Printed dataset examples, graph topology statistics (nodes, edges, sparsity, degree distribution, feature shapes, train/val/test splits), and bipartite subgraph visualization.
- [x] **Architecture Inspection (Part 1):** Explicit `SimpleMPNNLayer(MessagePassing)` + `GATv2Conv` heterogeneous architecture, printed model summary, and trainable parameter count.
- [x] **Architectural Ablations (Part 1 — 4 Configurations):** Controlled comparison across `mean`, `sum`, multi-head `attention` (`GATv2Conv`), and deeper 4-layer network without residuals (`MPNN-4L-mean-nores`).
- [x] **Results & Analysis (Part 1):** Training loss & validation RMSE learning curves, quantitative test metrics vs. baselines, held-out test predictions, and Top-5 personalized recommendations.

---

## Project Tracks

### Track 1: Non-Physics Domain (Base — 3 pts) ✅ Implemented
- **Notebook:** [`notebooks/01_movie_recommendation_gnn.ipynb`](notebooks/01_movie_recommendation_gnn.ipynb)
- **Dataset:** MovieLens Latest Small (`ml-latest-small`: 610 users, 9,742 movies, 100,836 ratings, 98.30% sparse).
- **Graph formulation:**
  - **Nodes ($V$):** `user` nodes (learnable embeddings) and `movie` nodes (19 multi-hot genre features + learnable embeddings).
  - **Edges ($E$):** Bidirectional edges `('user', 'rates', 'movie')` and `('movie', 'rev_rates', 'user')` carrying standardized rating edge features, with zero-leakage dynamic 80/20 message-passing vs. supervision splitting during training.
  - **Task:** Edge-level rating prediction (RMSE / MAE) and Top-5 personalized unseen movie recommendations.

### Track 2: Physics Domain (Extension — 5 pts)
- **Target problem:** Learning physical dynamics of interacting particles / coupled bodies (e.g., 2D N-body gravitational or spring-mass system) inspired by DeepMind's **Graph Network-based Simulators (GNS)** and **MeshGraphNets**.
- **Graph formulation:**
  - **Nodes ($V$):** Physical particles/bodies with state features (velocity history, mass/material properties, boundary distances).
  - **Edges ($E$):** Dynamic proximity edges connecting particles within interaction radius $R$ (or structural spring/mesh edges) with **relative displacement and distance** $[(\mathbf{p}_i - \mathbf{p}_j), \|\mathbf{p}_i - \mathbf{p}_j\|]$ to enforce spatial translation invariance.
  - **Dynamics & Integration:** Encode–Process–Decode GNN predicts per-particle accelerations $\ddot{\mathbf{p}}_i$, integrated forward via semi-implicit Euler integration to produce multi-step trajectory rollouts.

---

## Architectural Experiments & Results

### Part 1 Results: MovieLens Bipartite GNN (4 Configurations)

All 4 GNN configurations were evaluated under an identical leakage-free 70/15/15 edge split (with dynamic 80/20 message-passing vs. supervision edge splitting per epoch):

| Config | Layer Type | Layers ($L$) | Aggregation | Residual | Params | Test RMSE | Test MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline: Global Mean* | — | 0 | — | — | 1 | 1.0391 | 0.8229 |
| *Baseline: Movie Mean* | — | 0 | — | — | 8,580 | 0.9808 | 0.7594 |
| **Exp 1: `MPNN-2L-mean`** | `SimpleMPNNLayer` | 2 | `mean` | Yes | 726,657 | 0.8638 | 0.6618 |
| **Exp 2: `MPNN-2L-sum`** | `SimpleMPNNLayer` | 2 | `sum` | Yes | 726,657 | 0.8663 | 0.6642 |
| **Exp 3: `GATv2-2L-attn`** | `GATv2Conv` (4 heads) | 2 | `attention` | Yes | **710,785** | **0.8601** | **0.6608** |
| **Exp 4: `MPNN-4L-mean-nores`** | `SimpleMPNNLayer` | 4 | `mean` | No | 777,089 | 0.8756 | 0.6792 |

*Key takeaway:* All GNN architectures outperform both non-graph baselines by **12.3%–17.2% RMSE**. Multi-head attention (`GATv2-2L-attn`) achieves the lowest Test RMSE & MAE with fewer parameters, while stacking 4 layers without residual connections (`MPNN-4L-mean-nores`) degrades test error due to **over-smoothing**.

---

## Repository Structure

```text
GNN-Neural-Network/
├── .gitignore
├── README.md
├── requirements.txt
└── notebooks/
    ├── 01_movie_recommendation_gnn.ipynb   # Part 1 (3 pts): MovieLens bipartite GNN (executed)
    └── 02_physics_gnn.ipynb                # Part 2 (+2 pts -> 5 pts): Upcoming
```

> **Status:** Part 1 (3/3 base points — Movie Recommendation GNN) is implemented, executed, and verified. Part 2 (Physics GNN for full 5/5 points) is next.

---

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name gnn-venv --display-name "Python (GNN .venv)"
```

---

## Key Literature & References

### Foundational GNN Architectures
1. **GCN:** Kipf & Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks* ([arXiv:1609.02907](https://arxiv.org/abs/1609.02907))
2. **MPNN:** Gilmer et al. (2017), *Neural Message Passing for Quantum Chemistry* ([arXiv:1704.01212](https://arxiv.org/abs/1704.01212))
3. **GraphSAGE:** Hamilton, Ying & Leskovec (2017), *Inductive Representation Learning on Large Graphs* ([arXiv:1706.02216](https://arxiv.org/abs/1706.02216))
4. **GAT:** Veličković et al. (2018), *Graph Attention Networks* ([arXiv:1710.10903](https://arxiv.org/abs/1710.10903))
5. **Graph Networks:** Battaglia et al. (2018), *Relational inductive biases, deep learning, and graph networks* ([arXiv:1806.01261](https://arxiv.org/abs/1806.01261))

### GNNs & Transformers for Physics Simulations (Reference Papers)
6. **GNS:** Sanchez-Gonzalez et al. (2020), *Learning to Simulate Complex Physics with Graph Networks*, ICML 2020 ([arXiv:2002.09405](https://arxiv.org/abs/2002.09405))
7. **MeshGraphNets:** Pfaff et al. (2021), *Learning Mesh-Based Simulation with Graph Networks*, ICLR 2021 ([arXiv:2010.03409](https://arxiv.org/abs/2010.03409))
8. **MultiScale MeshGraphNets:** Fortunato et al. (2022), *MultiScale MeshGraphNets*, ICML AI4Science Workshop 2022 ([arXiv:2210.00612](https://arxiv.org/abs/2210.00612))
9. **Mesh Transformers:** Garnier et al. (2025), *Training Transformers for Mesh-Based Simulations* ([arXiv:2508.18051](https://arxiv.org/abs/2508.18051))
