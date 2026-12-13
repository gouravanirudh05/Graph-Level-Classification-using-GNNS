# Graph-Level Classification using GNNs

This is our course project for Graph Neural Networks (Semester 7). We compare three GNNs (GCN, GIN and GraphGPS) on three graph classification datasets: UPFD Gossipcop, PROTEINS and FRANKENSTEIN. Each model is tuned separately on each dataset, and then we run several analyses to understand what the models are actually learning.

**Team:** Gourav Anirudh (IMT2023005), SVN Sathvik (IMT2023001), Arnav Oruganty (IMT2023078)

The full report is in [`report/main.pdf`](report/main.pdf). Its LaTeX source is `report/main.tex`.

## Results

Test accuracy (mean ± std over 10 seeds):

| Dataset | GCN⁺ | GIN⁺ | GraphGPS | Best simple baseline |
|---|---|---|---|---|
| UPFD Gossipcop | 0.970 ± 0.002 | **0.972 ± 0.003** | 0.971 ± 0.005 | 0.937 (news node features) |
| PROTEINS | 0.756 ± 0.022 | 0.761 ± 0.025 | **0.778 ± 0.016** | 0.759 (bag of nodes) |
| FRANKENSTEIN | 0.730 ± 0.017 | 0.720 ± 0.020 | **0.733 ± 0.015** | 0.576 (molecule size) |

On UPFD we also trained an MLP that does not use the edges at all. It got 0.979 ± 0.003, slightly better than all three GNNs.

Some things we found:
- On UPFD the three models are basically tied. Removing all the retweet edges actually improves accuracy a little, but masking the users' text drops accuracy to chance. So the information is in the users, not in the cascade structure.
- On FRANKENSTEIN the bonds are what matter. Without them, all models drop by 14–19 points, down to roughly the majority class.
- On PROTEINS GraphGPS is the best model, and it needs both its local GIN branch and its global attention. Removing either one costs 3–4 points.
- Batch norm, residuals, the FFN, dropout and positional encodings help mostly as a group. Turning them all off costs about 20 points on UPFD for GCN⁺ and GraphGPS. GraphGPS doesn't train at all without batch norm.
- DiffPool and MinCutPool use a lot more memory than simple mean/max pooling but are not more accurate. On UPFD, max pooling was the best readout for every model.

## Datasets

| Dataset | Graphs | Node features | Avg nodes / edges | Task | Split |
|---|---|---|---|---|---|
| UPFD Gossipcop | 5,464 | 310 (spaCy text + profile) | 58 / 56.5 | fake vs real news | official PyG split |
| PROTEINS | 1,113 | 4 (SSE type + length) | 39 / 73 | enzyme vs non-enzyme | stratified |
| FRANKENSTEIN | 4,337 | 780 (MNIST pixels per atom) | 16.9 / 17.9 | mutagenic vs not | stratified |

All datasets are loaded through PyTorch Geometric and download automatically. UPFD cascades are directed trees, so we make them undirected before computing the random-walk positional encodings. Otherwise the encodings are all zero.

## Models

- **GCN⁺**: GCNConv layers
- **GIN⁺**: GINConv layers
- **GraphGPS**: a GINConv branch plus global multi-head attention in every layer

All three models share the same block: conv → BatchNorm → ReLU → dropout → residual → feed-forward layer, with random-walk positional encodings added at the input. Each of these parts can be switched off, which we use for the ablations.

The readout is also a hyperparameter. The options are mean, max, sum, SAGPool, DiffPool and MinCutPool. On FRANKENSTEIN we also use a degree-wise mean, which averages atoms with 1, 2 and 3+ bonds separately; the search picked it for all three models there.

## How we trained

- Random search over 30 settings (width, depth, dropout, learning rate, weight decay, readout, and attention heads for GraphGPS), each trained with 3 seeds and picked by validation accuracy.
- The best setting is retrained with 10 new seeds. We report accuracy, macro-F1 and ROC-AUC.
- Training uses Adam, early stopping on validation accuracy and gradient clipping.

## Analyses (Milestone 3)

We ran all six analyses from the brief for every model on every dataset:
- **Ablation**: each component switched off; edges removed; constant features; deeper models (2–16 layers)
- **Visualisation**: t-SNE of the graph embeddings, with misclassified graphs marked
- **Efficiency**: parameters, time per epoch, inference time and peak GPU memory
- **Robustness**: random edge removal and Gaussian noise on the features
- **Error analysis**: accuracy grouped by graph size, shape and degree
- **Explainability**: GNNExplainer and masking of feature blocks

## Repository layout

```
UPFD/
  GCNPlus/   gcn_plus_upfd.ipynb       Results/
  GINPlus/   gin_plus_upfd.ipynb       Results/
  GraphGPS/  graphgps_upfd.ipynb       Results/
  MLP/       mlp_upfd.ipynb            Results/
Proteins/
  GCNPlus/   gcn_plus_proteins.ipynb   Results/
  GINPlus/   gin_plus_proteins.ipynb   Results/
  GraphGPS/  graphgps_proteins.ipynb   Results/
Frankstein/
  GCNPlus/   gcn_plus_frankenstein.ipynb    Results/
  GINPlus/   gin_plus_frankenstein.ipynb    Results/
  GraphGPS/  graphgps_frankenstein.ipynb    Results/
```


## Running the notebooks

Every notebook is self-contained, and every code cell has a markdown cell explaining it.

1. Open the notebook on Kaggle or Colab with a GPU and internet turned on.
2. Run all cells. The first cell installs PyTorch Geometric, and the dataset downloads automatically.
3. The results and plots are saved in the working directory.

On a T4 GPU, each notebook takes between about 40 minutes and 5.5 hours, depending on the model and dataset (GraphGPS on FRANKENSTEIN is the slowest). For a quick test, reduce the number of epochs, trials and seeds in the "experiment budget" cell at the top.
