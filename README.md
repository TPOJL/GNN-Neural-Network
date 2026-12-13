# GNN-Neural-Network

Graph Neural Networks (GNN) project designed for the full **5/5 points** scope: training, evaluating, and comparing GNN architectures across both a **non-physics graph problem** and a **physics-based dynamical simulation problem**.

---

## Assignment Objectives (5/5 pts)

> *Wytrenuj prostą grafową sieć neuronową na wybranym przez siebie zbiorze danych. Zaprezentuj — wyświetl w kodzie przykłady i statystyki danych, architekturę sieci i uzyskane wyniki. Poeksperymentuj z architekturą sieci — różną liczbą warstw sieci, funkcjami agregacji itp. (3–4 konfiguracje). Sprawdzane też będzie zrozumienie sposobu działania GNN.*
>
> - **3 pkt:** zbiór danych niezwiązany z fizyką (np. problem rekomendacji filmów)
> - **5 pkt (cel projektu):** DODATKOWO problem związany z fizyką

### Deliverables Checklist

- [ ] **Part 1 — Non-Physics GNN (3 pts):** End-to-end GNN pipeline on a non-physics graph dataset (e.g., bipartite User–Movie recommendation / link prediction or citation/social graph classification).
- [ ] **Part 2 — Physics GNN (+2 pts → 5 pts):** End-to-end message-passing GNN for a physics problem (e.g., interacting particle / spring-mass / N-body dynamics using relative-coordinate Encode–Process–Decode message passing inspired by GNS & MeshGraphNets).
- [ ] **Data Exploration in Code:** Printed dataset examples, graph topology statistics (nodes, edges, degree distribution, feature shapes, train/val/test splits), and graph visualizations.
- [ ] **Architecture Inspection:** Explicit model summary, layer dimensions, parameter counts, and message-passing flow.
- [ ] **Architectural Ablations (4 Configurations):** Systematic comparison across different layer depths, aggregation operators (`sum`, `mean`, `max`), and message-passing/attention layers.
- [ ] **Results & Analysis:** Training/validation curves, quantitative test metrics, sample predictions, and failure/over-smoothing analysis.

---

## Project Tracks

### Track 1: Non-Physics Domain (Base — 3 pts)
- **Target problem:** Link prediction / rating prediction on a heterogeneous bipartite User–Movie graph (e.g., MovieLens) or node/graph classification benchmark.
- **Graph formulation:**
  - **Nodes ($V$):** Users and Movies with node feature vectors (or learned embeddings).
  - **Edges ($E$):** Interactions / ratings connecting users and movies.
  - **Task:** Learn structural + feature representations via message passing and predict missing links or interaction scores.

### Track 2: Physics Domain (Extension — 5 pts)
- **Target problem:** Learning physical dynamics of interacting particles / coupled bodies (e.g., 2D N-body gravitational or spring-mass system) inspired by DeepMind's **Graph Network-based Simulators (GNS)** and **MeshGraphNets**.
- **Graph formulation:**
  - **Nodes ($V$):** Physical particles/bodies with state features (velocity history, mass/material properties, boundary distances).
  - **Edges ($E$):** Dynamic proximity edges connecting particles within interaction radius $R$ (or structural spring/mesh edges) with **relative displacement and distance** $[(\mathbf{p}_i - \mathbf{p}_j), \|\mathbf{p}_i - \mathbf{p}_j\|]$ to enforce spatial translation invariance.
  - **Dynamics & Integration:** Encode–Process–Decode GNN predicts per-particle accelerations $\ddot{\mathbf{p}}_i$, integrated forward via semi-implicit Euler integration to produce multi-step trajectory rollouts.

---

## Planned Architectural Experiments (4 Configurations)

To analyze how inductive biases, neighborhood aggregation, and receptive-field depth affect GNN performance, each track evaluates 4 controlled configurations:

| Config | Architecture / Layer Type | Depth ($L$ layers) | Aggregation (`aggr`) | Key Hypothesis Tested |
| :--- | :--- | :---: | :---: | :--- |
| **Exp 1 (Baseline)** | Simple MPNN / GraphSAGE / GCN | 2 | `mean` | Local 2-hop baseline; stable variance across varying node degrees |
| **Exp 2 (Aggregation)** | GraphSAGE / MPNN | 2 | `sum` | Preserves neighborhood cardinality / total force superposition (crucial in physics) |
| **Exp 3 (Aggregation / Attention)** | GraphSAGE (`max`) or GAT | 2 | `max` / attention | Highlights dominant neighbor signals vs. learned pairwise importance weights |
| **Exp 4 (Depth & Over-smoothing)** | Deep GNN (with vs. without residual) | 4–6 | `sum` / `mean` | Tests wider $k$-hop receptive field vs. over-smoothing / gradient degradation |

---

## Planned Repository Structure

```text
GNN-Neural-Network/
├── .gitignore
├── README.md
├── requirements.txt                # Planned: PyTorch, PyTorch Geometric, NumPy, Matplotlib, NetworkX
├── notebooks/                      # Planned: Interactive walkthroughs (stats, architecture, experiments, plots)
│   ├── 01_non_physics_gnn.ipynb
│   └── 02_physics_gnn.ipynb
├── src/                            # Planned: Modular datasets, GNN models, training & evaluation scripts
│   ├── datasets/
│   ├── models/
│   └── utils/
└── results/                        # Planned: Saved comparison tables and lightweight static figures
```

> **Status:** Repository initialized with project plan, theoretical scope, and git configuration. Code and experiment notebooks are upcoming.

---

## Environment Setup (Planned Stack)

Recommended stack for implementation:
- **Python 3.10+**
- **PyTorch** & **PyTorch Geometric (PyG)**
- **NumPy**, **Pandas**, **Scikit-learn**, **NetworkX**, **Matplotlib / Seaborn**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torch-geometric numpy pandas scikit-learn networkx matplotlib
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
