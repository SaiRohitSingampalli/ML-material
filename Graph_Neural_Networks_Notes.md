# GRAPH NEURAL NETWORKS — MESSAGE PASSING, GCN, HOMOPHILY, OVER-SMOOTHING, LINK PREDICTION AND EXPRESSIVENESS

Interview-track companion to notebook 20 (knowledge graphs and GraphRAG: notebook 42 and `GenAI_Engineering_Notes.md` §11.7; spectral background: `Linear_Algebra_Notes.md` Part 7). Numbers quoted come from the notebook's small CPU experiments on Zachary's karate club and generated graphs; they illustrate mechanisms, not benchmark results.

| Part | Topic | Notebook |
|---|---|---|
| 1 | Graph basics and classic features | 20 |
| 2 | Message passing and the GCN | 20 |
| 3 | When GNNs help: homophily, over-smoothing, expressiveness | 20 |
| 4 | Tasks: node, link and graph prediction | 20 |
| 5 | The GNN family, scaling and applications | 20 |
| 6 | Rapid-fire questions | — |

<!-- toc -->
**Contents**

- [PART 0 — CHEAT SHEET](#part-0--cheat-sheet)
- [PART 1 — GRAPH BASICS AND CLASSIC FEATURES](#part-1--graph-basics-and-classic-features)
  - [1.1 Representation](#11-representation)
  - [1.2 Hand-made features (the pre-GNN baseline)](#12-hand-made-features-the-pre-gnn-baseline)
  - [1.3 Label propagation](#13-label-propagation)
- [PART 2 — MESSAGE PASSING AND THE GCN](#part-2--message-passing-and-the-gcn)
  - [2.1 The message-passing template](#21-the-message-passing-template)
  - [2.2 GCN (Kipf & Welling, 2017)](#22-gcn-kipf--welling-2017)
  - [2.3 Semi-supervised node classification](#23-semi-supervised-node-classification)
- [PART 3 — WHEN GNNS HELP](#part-3--when-gnns-help)
  - [3.1 Homophily vs heterophily](#31-homophily-vs-heterophily)
  - [3.2 Over-smoothing and over-squashing](#32-over-smoothing-and-over-squashing)
  - [3.3 Expressiveness: the Weisfeiler–Lehman limit](#33-expressiveness-the-weisfeilerlehman-limit)
- [PART 4 — TASKS](#part-4--tasks)
  - [4.1 Node classification](#41-node-classification)
  - [4.2 Link prediction](#42-link-prediction)
  - [4.3 Graph classification and regression](#43-graph-classification-and-regression)
- [PART 5 — THE FAMILY, SCALING AND APPLICATIONS](#part-5--the-family-scaling-and-applications)
  - [5.1 Architectures](#51-architectures)
  - [5.2 Scaling](#52-scaling)
  - [5.3 Applications](#53-applications)
- [PART 6 — RAPID-FIRE QUESTIONS](#part-6--rapid-fire-questions)
<!-- /toc -->

---

# PART 0 — CHEAT SHEET

| Concept | One line |
|---|---|
| Graph | nodes + edges (directed/undirected, weighted, typed); stored as edge lists because real graphs are sparse |
| Adjacency $A$ | $A_{ij}=1$ if connected; degree = row sum |
| Message passing | message → permutation-invariant aggregate (sum/mean/max) → update; k layers = k-hop receptive field |
| GCN | $H' = \sigma(\hat A H W)$, $\hat A = \tilde D^{-1/2}(A+I)\tilde D^{-1/2}$ |
| GraphSAGE | sample neighbours, concatenate self with aggregate; inductive |
| GAT | attention weights over neighbours |
| GIN | sum aggregation + MLP; as expressive as 1-WL |
| Homophily | neighbours share labels — averaging helps; heterophily — it hurts |
| Over-smoothing | many layers make all node vectors converge; use 2–4 layers, residuals, normalisation |
| 1-WL limit | message passing can't distinguish 1-WL-equivalent graphs or count triangles |
| Link prediction | encoder embeddings + dot-product decoder, negatives sampled; AUC on held-out edges |
| Graph classification | message passing + readout (sum/mean/max pooling) |

---

# PART 1 — GRAPH BASICS AND CLASSIC FEATURES

## 1.1 Representation
$G = (V, E)$; adjacency matrix (dense, $O(n^2)$) vs edge list / CSR (sparse, $O(|E|)$). Node, edge and graph features; heterogeneous graphs have several node/edge types (users, items, merchants); dynamic graphs change over time. Zachary's karate club: 34 nodes, 78 edges, density 0.14.

## 1.2 Hand-made features (the pre-GNN baseline)
Degree, **PageRank** (stationary distribution of a random walk with teleport — the leading eigenvector of the Google matrix; karate club leaders: node 33 PageRank 0.097, node 0 0.089), **clustering coefficient** (fraction of a node's neighbour pairs that are connected), shortest-path distances, centralities (betweenness, closeness, eigenvector), node2vec/DeepWalk embeddings (random walks + skip-gram). Feed them to an ordinary model — still a strong baseline.

## 1.3 Label propagation
Semi-supervised: unlabelled nodes repeatedly take the average label distribution of their neighbours, known labels clamped. Relies on homophily. Karate club: labelling only the two leaders gave 0.97 accuracy on the other 32 members.

---

# PART 2 — MESSAGE PASSING AND THE GCN

## 2.1 The message-passing template
$h_v^{(l+1)} = \text{UPDATE}\big(h_v^{(l)}, \text{AGG}\{\text{MSG}(h_u^{(l)}, h_v^{(l)}, e_{uv}) : u \in \mathcal N(v)\}\big)$. The aggregator must be **permutation invariant** (sum, mean, max, attention). Weights are shared across nodes (like a CNN's filter across positions). After $k$ layers a node sees its $k$-hop neighbourhood. In the notebook, pure-Python message passing = the NumPy matrix form $\tilde D^{-1}\tilde A X$.

## 2.2 GCN (Kipf & Welling, 2017)
$H^{(l+1)} = \sigma(\hat A H^{(l)} W^{(l)})$ with self-loops and symmetric normalisation (message $u\to v$ scaled by $1/\sqrt{d_u d_v}$ so hubs don't dominate). Derived as a first-order approximation of spectral graph convolutions (Chebyshev filters on the Laplacian). Even untrained propagation separates the karate-club communities (~80% after ~4 steps) — then over-smooths back to chance.

## 2.3 Semi-supervised node classification
Generated citation graph: 600 nodes, 4 topics, 76% edge homophily, noisy 50-d features, 80 labels (13%). Features only: logistic regression 0.764, MLP 0.790; graph only (label propagation) 0.900; **GCN (both) 0.986**. Averaging with same-topic neighbours denoises features. Transductive (graph fixed, test nodes present in training) vs inductive (new nodes/graphs at test time — GraphSAGE, GIN).

---

# PART 3 — WHEN GNNS HELP

## 3.1 Homophily vs heterophily
Edge homophily = fraction of edges joining same-label nodes. GCN-style averaging assumes it. Heterophilous graph in the notebook: MLP 0.738, GCN 0.467, **GraphSAGE-style (self features kept separate) 0.771**. Fixes: separate self/neighbour weights (SAGE, H2GCN), attention (GAT), signed/higher-order aggregation, using 2-hop neighbours. Always compare with a graph-free baseline.

## 3.2 Over-smoothing and over-squashing
Repeated averaging converges every node to (nearly) the same vector (the leading eigenvector of $\hat A$) → most GNNs have 2–4 layers. Mitigations: residual/jumping-knowledge connections, PairNorm, DropEdge, initial-residual (GCNII). **Over-squashing**: information from exponentially many distant nodes squeezed into fixed-size vectors through bottleneck edges → graph rewiring, virtual nodes, graph transformers.

## 3.3 Expressiveness: the Weisfeiler–Lehman limit
Message-passing GNNs are at most as powerful as the 1-WL colour-refinement test (Xu et al. 2019; GIN with sum aggregation + MLP reaches it; mean/max aggregators are weaker — they can't count neighbours). They can't count triangles or distinguish regular graphs of equal degree. Notebook: two-community graphs vs random graphs with the same number of edges — degree-only GNN 0.50 (chance), adding the clustering coefficient 0.97. Remedies: structural features (cycle counts), positional encodings (Laplacian eigenvectors, random-walk), random node features, higher-order (k-WL) GNNs, subgraph GNNs.

---

# PART 4 — TASKS

## 4.1 Node classification
Cross-entropy on labelled nodes; full-batch on small graphs, neighbour sampling / cluster batching on large ones. Watch for leakage: test nodes' labels must not flow through features.

## 4.2 Link prediction
Hide edges → encode the remaining graph → score pairs (dot product, MLP, DistMult for typed edges) → positives vs sampled negatives (BCE or BPR). Evaluate AUC/MRR/Hits@k on held-out edges; split edges carefully (no message passing over the test edges; time-based splits for dynamic graphs). Notebook: feature similarity 0.534, common neighbours 0.532 (sparse graph: few shared friends), GCN encoder 0.678 vs a ceiling of 0.748 (edges were random within topics). On real social graphs, common neighbours / Adamic–Adar are strong baselines.

## 4.3 Graph classification and regression
Message passing → readout (sum, mean, max, attention pooling; hierarchical pooling such as DiffPool) → MLP. Molecules (toxicity, solubility), programs (malware), proteins. Sum readout keeps size information; mean doesn't.

---

# PART 5 — THE FAMILY, SCALING AND APPLICATIONS

## 5.1 Architectures
GCN; GraphSAGE (sampled neighbours, concat, inductive, mean/LSTM/pool aggregators); GAT (attention coefficients $\alpha_{uv} = \mathrm{softmax}_u(\mathrm{LeakyReLU}(a^\top[Wh_u\Vert Wh_v]))$, multi-head); GIN; R-GCN (relation-specific weights, knowledge graphs); MPNN with edge features (chemistry); equivariant GNNs for 3-D molecules (SchNet, EGNN); graph transformers (full attention + structural encodings: Graphormer, GPS). Temporal GNNs (TGN) for evolving graphs.

## 5.2 Scaling
Neighbour sampling (GraphSAGE, PinSage random-walk importance sampling), cluster/subgraph batching (Cluster-GCN, GraphSAINT), precomputed propagation (SGC, SIGN: $\hat A^kX$ computed once, then an MLP), sparse kernels and partitioning (PyG, DGL). Billions of edges: distributed graph stores, embedding tables.

## 5.3 Applications
Recommendation (PinSage at Pinterest, user–item bipartite graphs; notebook 19), fraud and anti-money-laundering (account–device–merchant graphs; heterophily is common — fraudsters connect to normal users), traffic/ETA (Google Maps), molecules and drug discovery, protein structure (AlphaFold's pair representations are graph-like), chip placement, physics simulation, knowledge-graph completion (notebook 42), code analysis.

---

# PART 6 — RAPID-FIRE QUESTIONS

**Why must the aggregator be permutation invariant?** A node's neighbours have no order; the output mustn't depend on how the edge list was stored.

**Why the symmetric normalisation in GCN?** So high-degree nodes don't dominate and feature scales stay stable across layers; $1/\sqrt{d_ud_v}$ also keeps $\hat A$'s eigenvalues in $(-1, 1]$.

**Why only 2–4 layers?** Over-smoothing (all nodes converge) and over-squashing; depth beyond the useful hop radius adds noise.

**When will a GCN lose to an MLP?** On heterophilous graphs, or when features are already strong and edges noisy.

**What can't message passing detect?** Anything 1-WL can't — e.g. triangle counts, regular graphs with equal degrees; add structural/positional features.

**GraphSAGE vs GCN?** SAGE samples neighbours (scales), keeps self features separate (heterophily) and is inductive.

**GAT vs GCN?** GAT learns per-neighbour weights instead of fixed degree-based ones.

**Why does GIN use sum aggregation?** Sum is injective on multisets (with an MLP), so it can count neighbours — mean and max can't.

**How do you evaluate link prediction without leakage?** Remove test edges from the message-passing graph; sample negatives; prefer time-based splits.

**Transductive vs inductive?** Transductive: test nodes are in the training graph; inductive: new nodes/graphs at test time.

**How do you scale to a billion edges?** Neighbour sampling or cluster batching, precomputed propagation (SGC/SIGN), distributed graph stores.

**Graph transformer vs GNN?** Global attention avoids over-squashing but needs positional/structural encodings and costs $O(n^2)$ (or sparse/linear attention).
