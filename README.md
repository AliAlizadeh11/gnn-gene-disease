# gnn-gene-disease

Implementation of **"Graph Neural Networks for Identifying Complex Gene–Disease
Associations in Rare Syndromes"** (Alizadeh, ICESUD 2026).

The paper frames rare-syndrome gene discovery as **link prediction** on a
heterogeneous biomedical graph (gene nodes, disease nodes; gene–disease,
gene–gene, and disease–disease edges), and benchmarks GCN, GraphSAGE, GAT,
R-GCN, and VGAE against classical baselines (random, Jaccard similarity,
random-walk propagation, Node2Vec+MLP).

## Project structure

```
gnn-gene-disease/
├── configs/
│   └── default.yaml                # all hyperparameters (see "Assumptions")
├── data/
│   ├── raw/                        # input CSVs (see schema below)
│   └── processed/                  # cached graph.pt + rare-disease test table
├── src/gdgnn/
│   ├── data/
│   │   ├── sources.py               # raw CSV loaders + schema docs
│   │   ├── preprocessing.py         # ID standardization, dedup, filtering, normalization
│   │   ├── graph_builder.py         # heterogeneous graph -> global-index GeneDiseaseGraph
│   │   └── splits.py                # train/val/test split + negative sampling
│   ├── models/
│   │   ├── encoders.py              # GCN, GraphSAGE, GAT, R-GCN
│   │   ├── vgae.py                  # Variational Graph Autoencoder
│   │   ├── decoders.py              # inner-product / MLP decoders
│   │   └── link_predictor.py        # encoder+decoder wrapper & factory
│   ├── training/
│   │   ├── losses.py                # BCE / VGAE ELBO
│   │   └── trainer.py               # Adam training loop + early stopping
│   ├── evaluation/
│   │   └── metrics.py               # ROC-AUC, PR-AUC, Precision@k, paired t-test
│   └── baselines/
│       ├── random_baseline.py
│       ├── jaccard.py
│       ├── random_walk.py           # random-walk-with-restart / network propagation
│       └── node2vec_mlp.py          # self-contained node2vec + MLP classifier
├── scripts/
│   ├── generate_synthetic_data.py   # synthetic DisGeNET/OMIM/HPO-like dataset
│   ├── prepare_data.py              # raw CSVs -> cached graph
│   ├── train.py                     # train one architecture / one seed
│   ├── evaluate.py                  # test-split + rare-disease benchmark evaluation
│   ├── predict.py                   # score arbitrary candidate gene-disease pairs
│   └── run_all_experiments.py       # reproduce paper's Table 3 (all methods x seeds)
├── tests/                           # pytest unit tests (data, models, metrics)
├── requirements.txt
└── pyproject.toml
```

## Installation

```bash
python3 -m venv .venv        # if your project directory is on exFAT/FAT32,
                              # create the venv elsewhere (symlinks unsupported)
                              # and just point PYTHONPATH at src/ as below
source .venv/bin/activate
pip install --upgrade pip

# CPU build shown; for a CUDA build use the matching index at
# https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

export PYTHONPATH="$(pwd)/src"
```

`torch_geometric` is installed from PyPI directly (works without the optional
`pyg-lib` / `torch-cluster` / `torch-scatter` packages, since none of this
codebase's layers — GCNConv, SAGEConv, GATConv, RGCNConv, VGAE — require
them; the Node2Vec baseline is a self-contained NumPy/PyTorch implementation
for the same reason, see Assumptions).

## Data

### Option A — synthetic data (default, runs immediately)

DisGeNET, OMIM, Orphanet, HGNC, STRING/BioGRID, and HPO all require
registration or licensed downloads and cannot be redistributed here. Generate
a synthetic dataset with matching schema and comparable community structure
(genes/diseases grouped into latent "modules", denser edges within a module
than across modules — giving the graph the kind of topology that makes
network-based link prediction meaningful):

```bash
python scripts/generate_synthetic_data.py \
    --num-genes 2000 --num-diseases 500 --num-modules 20 \
    --num-rare-diseases 120 --seed 42 --out-dir data/raw
```

### Option B — real data

Populate `data/raw/` with the following CSVs (schema documented in
[`src/gdgnn/data/sources.py`](src/gdgnn/data/sources.py)):

| File | Columns | Source |
|---|---|---|
| `genes.csv` | `hgnc_id, symbol, gene_type` | HGNC |
| `diseases.csv` | `disease_id, name, source` | OMIM + Orphanet |
| `gene_disease_associations.csv` | `hgnc_id, disease_id, score, source` | DisGeNET v7.0 (+ OMIM Morbid Map, Orphanet) |
| `gene_gene_interactions.csv` | `hgnc_id_1, hgnc_id_2, weight` | STRING / BioGRID |
| `disease_disease_similarity.csv` | `disease_id_1, disease_id_2, weight` | HPO term-overlap similarity |
| `rare_disease_ground_truth.csv` | `hgnc_id, disease_id` | Ehrhart et al. (2021) rare-disease set |

Then build the graph:

```bash
python scripts/prepare_data.py --config configs/default.yaml
```

## Training

Train a single architecture (`gcn`, `graphsage`, `gat`, `rgcn`, or `vgae`):

```bash
python scripts/train.py --config configs/default.yaml --architecture graphsage --seed 0
```

Saves a checkpoint (`results/graphsage_seed0.pt`) and test-split metrics
(`results/graphsage_seed0_metrics.json`).

## Evaluation

Evaluate a checkpoint on both the held-out test split and the fully separate
rare-disease ground-truth benchmark (Ehrhart-style):

```bash
python scripts/evaluate.py --config configs/default.yaml \
    --architecture graphsage --seed 0 --checkpoint results/graphsage_seed0.pt
```

Reproduce the paper's Table 3 (all 5 GNNs + 4 baselines, mean±std over
`training.num_seeds` seeds, plus a paired t-test between the best GNN and
best baseline):

```bash
python scripts/run_all_experiments.py --config configs/default.yaml
```

## Inference

Score arbitrary candidate gene-disease pairs (CSV with `hgnc_id,disease_id`
columns; pairs need not be known associations):

```bash
python scripts/predict.py --config configs/default.yaml \
    --architecture graphsage --checkpoint results/graphsage_seed0.pt \
    --input candidates.csv --output predictions.csv
```

## Tests

```bash
python -m pytest tests/ -v
```

## Method summary (paper -> code)

| Paper element | Implementation |
|---|---|
| Heterogeneous graph G (gene, disease nodes; gene-disease / gene-gene / disease-disease edges) | `GeneDiseaseGraph` ([`graph_builder.py`](src/gdgnn/data/graph_builder.py)): global index space `[0,num_genes)` genes, `[num_genes, num_genes+num_diseases)` diseases |
| ID standardization, dedup, high-confidence filtering, imputation, normalization/one-hot | [`preprocessing.py`](src/gdgnn/data/preprocessing.py) |
| GCN (Kipf & Welling 2017) | [`GCNEncoder`](src/gdgnn/models/encoders.py) — stacked `GCNConv` |
| GraphSAGE (mean aggregation) | `GraphSAGEEncoder` — stacked `SAGEConv` |
| GAT (attention) | `GATEncoder` — stacked `GATConv`, multi-head |
| R-GCN (relation-specific weights for gene-gene / gene-disease / disease-disease) | `RGCNEncoder` — `RGCNConv` with `edge_type` |
| VGAE (unsupervised, inner-product decoder) | [`vgae.py`](src/gdgnn/models/vgae.py) — `VariationalGCNEncoder` + `torch_geometric.nn.VGAE` |
| Decoder (inner product / small NN) | [`decoders.py`](src/gdgnn/models/decoders.py) |
| BCE training, Adam, early stopping | [`trainer.py`](src/gdgnn/training/trainer.py) |
| 70/15/15 split, balanced negative sampling | [`splits.py`](src/gdgnn/data/splits.py) |
| ROC-AUC, PR-AUC, Precision@15, paired t-test, mean±std over seeds | [`metrics.py`](src/gdgnn/evaluation/metrics.py) |
| Baselines: random, node2vec+MLP, Jaccard, random-walk propagation | [`baselines/`](src/gdgnn/baselines/) |
| Rare-disease (Ehrhart) held-out benchmark | `scripts/generate_synthetic_data.py` (synthetic analog) + `scripts/evaluate.py::evaluate_rare_disease_benchmark` |

## Assumptions

The paper describes architectures, training protocol ranges, and evaluation
metrics in prose but omits some concrete values (its Table 2 hyperparameters
and Table 1 dataset-scale table are referenced but not reproduced in the
source markdown). Where details were missing, standard practice was used and
is documented here:

1. **Hyperparameters** ([`configs/default.yaml`](configs/default.yaml)): 2
   layers, hidden width 128, embedding dim 64, dropout 0.3, Adam
   `lr=0.01, weight_decay=5e-4`, up to 200 epochs with early stopping
   (patience 20 on validation loss) — all within the paper's stated ranges
   ("2-3 hidden layers", "64-128" dims).
2. **Real data access**: DisGeNET/OMIM/Orphanet/HGNC/STRING/HPO require
   registration/licenses and are not redistributable, so
   `scripts/generate_synthetic_data.py` produces a structurally analogous
   synthetic dataset (same CSV schema) so the full pipeline is runnable
   out of the box. Swap in real downloads via the schema in `sources.py`.
3. **Message-passing convention for link prediction**: only gene-disease
   edges are the prediction target and are split 70/15/15; gene-gene and
   disease-disease edges are treated as always-known auxiliary relations
   (never split). Train-phase message passing uses train positives only;
   val-phase reuses train positives (no leakage); test-phase uses
   train+val positives — the standard transductive convention (matches
   `torch_geometric.transforms.RandomLinkSplit`'s behavior).
4. **Non-relational encoders (GCN/GraphSAGE/GAT/VGAE) on a heterogeneous
   graph**: since the paper states only R-GCN is explicitly extended to
   "handle multiple edge types... with relation-specific weights," the
   other architectures operate on the union graph (all edges, one shared
   weight matrix per layer) via `HeteroInputProjection`, which linearly
   projects gene and disease raw features (different widths) into one
   shared embedding table before message passing.
5. **Precision@15**: implemented both as a global top-k metric over the
   evaluation set (`precision_at_k`, used for the Table-3-style summary)
   and as a per-disease ranking metric (`per_disease_precision_at_k`, used
   for the rare-disease gene-prioritization benchmark) — the paper's
   phrasing ("correctly rank true causal genes at the top... 90% of top-15
   predictions are true links") matches the per-disease formulation for
   that specific result.
6. **Node2Vec+MLP baseline**: the paper's baseline section says "logistic
   regression on node2vec embeddings" while Table 3 names the method
   "Node2Vec+MLP" — implemented as a small MLP classifier (which subsumes
   logistic regression) to match the table name. Node2Vec itself is a
   self-contained biased-random-walk + skip-gram-negative-sampling
   implementation (NumPy + plain PyTorch) rather than
   `torch_geometric.nn.Node2Vec`, because that class requires the optional
   `pyg-lib`/`torch-cluster` packages, which need prebuilt wheels matching
   the exact installed torch version and are not always installable.
7. **Node/edge features**: genes get one-hot `gene_type`; diseases get
   one-hot `source` (OMIM/Orphanet); gene-gene and disease-disease edges
   carry a normalized scalar `weight`. The paper mentions "expression" as
   an example continuous feature but does not fix a concrete feature set,
   so this uses the categorical fields it does specify.
8. **Rare-disease ground-truth evaluation**: modeled as a fully separate,
   never-trained-on set of true gene-disease pairs (paper: Ehrhart et al.
   dataset "used as a held-out test of rare-syndrome links"), scored with
   the model's final encoder over the complete known graph plus sampled
   non-associated negatives restricted to the same diseases.
