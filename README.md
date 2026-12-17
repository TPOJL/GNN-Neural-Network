# GNN-Neural-Network

Graph Neural Networks (GNN) project designed for the full **5/5 points** scope: training, evaluating, and comparing GNN architectures across both a **non-physics graph problem** and a **physics-based dynamical simulation problem**.

---

## Assignment Objectives (5/5 pts)

> *Wytrenuj prostą grafową sieć neuronową na wybranym przez siebie zbiorze danych. Zaprezentuj — wyświetl w kodzie przykłady i statystyki danych, architekturę sieci i uzyskane wyniki. Poeksperymentuj z architekturą sieci — różną liczbą warstw sieci, funkcjami agregacji itp. (3–4 konfiguracje). Sprawdzane też będzie zrozumienie sposobu działania GNN.*
>
> - **3 pkt:** zbiór danych niezwiązany z fizyką (np. problem rekomendacji filmów)
> - **5 pkt (cel projektu):** DODATKOWO problem związany z fizyką

### Deliverables Checklist

- [x] **Part 1 — Non-Physics GNN (3 pts):** Heterogeneous bipartite GNN for Movie Recommendation on MovieLens Latest Small ([zadanie6_gnn.ipynb](notebooks/zadanie6_gnn.ipynb)).
- [x] **Part 2 — Physics GNN (+2 pts → 5/5 pts):** Spatial message-passing GNN for 2D interacting spring-mass particle dynamics inspired by DeepMind GNS (`arXiv:2002.09405`), included as **PART 2 (5 pkt)** in [zadanie6_gnn.ipynb](notebooks/zadanie6_gnn.ipynb).
- [x] **Data Exploration in Code (Parts 1 & 2):** Printed dataset examples, graph topology statistics, degree distributions, and graph visualizations for both domains.
- [x] **Architecture Inspection (Parts 1 & 2):** Explicit PyTorch Geometric `MessagePassing` layers (`SimpleMPNNLayer`, `GATv2Conv`, `PhysicsMPNNLayer`), printed model summaries, and parameter counts.
- [x] **Architectural Ablations (4 Configurations per Track):** Controlled comparisons across aggregation functions (`mean`, `sum`, `max`, `attention`) and network depth (`1`, `2`, `4` layers).
- [x] **Results & Analysis (Parts 1 & 2):** Visible epoch-by-epoch training logs, loss & validation RMSE curves, quantitative test metrics vs. baselines, Top-5 movie recommendations, and 25-step 2D physics trajectory rollouts.

---

## Project Tracks

### Track 1: Non-Physics Domain (Base — 3 pts) ✅ Implemented
- **Notebook:** [`notebooks/zadanie6_gnn.ipynb`](notebooks/zadanie6_gnn.ipynb)
- **Dataset:** MovieLens Latest Small (`ml-latest-small`: 610 users, 9,742 movies, 100,836 ratings, 98.30% sparse).
- **Graph formulation:**
  - **Nodes ($V$):** `user` nodes (learnable embeddings) and `movie` nodes (19 multi-hot genre features + learnable embeddings).
  - **Edges ($E$):** Bidirectional edges `('user', 'rates', 'movie')` and `('movie', 'rev_rates', 'user')` carrying standardized rating edge features, with zero-leakage dynamic 80/20 message-passing vs. supervision splitting during training.
  - **Task:** Edge-level rating prediction (RMSE / MAE) and Top-5 personalized unseen movie recommendations.

### Track 2: Physics Domain (Extension — 5 pts) ✅ Implemented
- **Notebook:** Part 2 inside [`notebooks/zadanie6_gnn.ipynb`](notebooks/zadanie6_gnn.ipynb)
- **Dataset:** 120 simulated 2D spring-mass particle trajectories (`2,940` train / `630` val / `630` test graph snapshots, split strictly by trajectory; 5–8 particles per system with varying spring connectivity degrees 1–7).
- **Graph formulation (GNS-style):**
  - **Nodes ($V$):** Physical particles with state features $[v_x, v_y, m, 1/m]$ — **no absolute coordinates $(x, y)$** to enforce spatial translation invariance.
  - **Edges ($E$):** Physical spring connections carrying **relative displacement, distance, and stiffness** $[\Delta x, \Delta y, \|\Delta\mathbf{p}\|, k_{ij}]$.
  - **Dynamics & Rollout:** Encode–Process–Decode `PhysicsGNN` predicts per-particle 2D accelerations $(\hat{a}_x, \hat{a}_y)$ over macro-step $\Delta t = 0.10\text{ s}$, integrated autoregressively via semi-implicit Euler for 25-step trajectory rollouts.

---

## Architectural Experiments & Results

### Part 1 Results: MovieLens Bipartite GNN (4 Configurations)

All 4 GNN configurations were evaluated under an identical leakage-free 70/15/15 edge split (with dynamic 80/20 message-passing vs. supervision edge splitting per epoch):

| Config | Layer Type | Layers ($L$) | Aggregation | Residual | Params | Test RMSE | Test MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline: Global Mean* | — | 0 | — | — | 1 | 1.0391 | 0.8229 |
| *Baseline: Movie Mean* | — | 0 | — | — | 8,580 | 0.9808 | 0.7594 |
| **Exp 1: `MPNN-2L-mean`** | `SimpleMPNNLayer` | 2 | `mean` | Yes | 726,657 | 0.8639 | 0.6619 |
| **Exp 2: `MPNN-2L-sum`** | `SimpleMPNNLayer` | 2 | `sum` | Yes | 726,657 | 0.8663 | 0.6641 |
| **Exp 3: `GATv2-2L-attn`** | `GATv2Conv` (4 heads) | 2 | `attention` | Yes | **710,785** | **0.8601** | **0.6578** |
| **Exp 4: `MPNN-4L-mean-nores`** | `SimpleMPNNLayer` | 4 | `mean` | No | 777,089 | 0.8745 | 0.6709 |

*Key takeaway (Part 1):* All GNN architectures outperform both non-graph baselines by **12.3%–17.2% RMSE**. Multi-head attention (`GATv2-2L-attn`) achieves the lowest Test RMSE & MAE with fewer parameters, while stacking 4 layers without residual connections (`MPNN-4L-mean-nores`) degrades test error due to **over-smoothing**.

### Part 2 Results: 2D Spring-Mass Physics GNN (4 Configurations)

All 4 physics GNN configurations were trained for 50 epochs and evaluated on unseen test trajectories (both 1-step acceleration RMSE and 25-step autoregressive trajectory rollout position RMSE):

| Config | Layer Type | Layers ($L$) | Aggregation | Params | Test Accel RMSE | Test Accel MAE | 25-Step Rollout Pos RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline: Zero Accel* | — | 0 | — | 0 | 1.3847 | 0.8957 | — |
| **Exp 1: `PhysGNN-2L-sum`** | `PhysicsMPNNLayer` | 2 | `sum` | 71,362 | **0.0962** | **0.0615** | **0.0433** |
| **Exp 2: `PhysGNN-1L-sum`** | `PhysicsMPNNLayer` | 1 | `sum` | 42,306 | 0.1105 | 0.0696 | 0.0545 |
| **Exp 3: `PhysGNN-2L-max`** | `PhysicsMPNNLayer` | 2 | `max` | 71,362 | 0.2569 | 0.1606 | 0.1400 |
| **Exp 4: `PhysGNN-2L-mean`** | `PhysicsMPNNLayer` | 2 | `mean` | 71,362 | 0.4843 | 0.2897 | 0.2441 |

*Key takeaway (Part 2):* In stark contrast to Part 1, **`sum` aggregation outperforms `mean` by ~5× in 1-step acceleration RMSE (`0.096` vs `0.484`) and ~5.6× in 25-step rollout error (`0.043` vs `0.244`)**, because physical forces obey **Newton's superposition principle** ($\mathbf{F}_i = \sum_j \mathbf{F}_{j\to i}$) rather than averaging over neighbors. Using 2 layers also beats 1 layer by capturing 2-hop force propagation across springs within $\Delta t = 0.10\text{ s}$.

---

## Repository Structure

```text
GNN-Neural-Network/
├── .gitignore
├── README.md
├── requirements.txt
└── notebooks/
    └── zadanie6_gnn.ipynb   # Full 5/5 pts: Part 1 (Movies) + Part 2 (Physics), executed
```

> **Status:** Complete **5/5 points** scope implemented, executed, and verified (Part 1: MovieLens Bipartite GNN + Part 2: 2D Spring-Mass Physics GNN).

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
