# Graph-Level Classification using GNNs

This is our course project for Graph Neural Networks (Semester 7). We compare three GNNs, GCN⁺, GIN⁺ and GraphGPS, on three binary graph classification datasets: UPFD Gossipcop, PROTEINS and FRANKENSTEIN. Each model is tuned separately on each dataset (Milestone 2). After that we run several analyses to understand what the models actually use for their predictions (Milestone 3).

**Team:** Gourav Anirudh (IMT2023005), SVN Sathvik (IMT2023001), Arnav Oruganty (IMT2023078)

## Datasets

| Dataset | Graphs | Node features | Avg nodes / edges | Task (label 1) | Split |
|---|---|---|---|---|---|
| UPFD Gossipcop | 5,464 | 310 (300 spaCy text + 10 profile) | 58.0 / 56.5 | fake news cascade | official PyG split |
| PROTEINS | 1,113 | 4 (SSE type one-hot + length) | 39.1 / 72.8 | non-enzyme | stratified |
| FRANKENSTEIN | 4,337 | 780 (MNIST pixels per atom) | 16.9 / 17.9 | mutagenic | stratified |

- **UPFD**: each graph is a retweet cascade. Node 0 is the news article and the other nodes are the users who shared it. The cascades are directed trees, so we make them undirected before computing the random-walk positional encodings; otherwise the encodings are all zero.
- **PROTEINS**: nodes are secondary-structure elements (helix, sheet, turn), and edges connect elements that are close in sequence or in space.
- **FRANKENSTEIN**: a mutagenicity dataset where every atom is replaced by an MNIST image of a digit that stands for the atom type.

Before training any GNN we fit three simple baselines that ignore the edges (test accuracy):

| Baseline | UPFD | PROTEINS | FRANKENSTEIN |
|---|---|---|---|
| Majority class | 0.501 | 0.598 | 0.553 |
| Graph size only | 0.752 | 0.741 | 0.576 |
| Features only (news node / bag of nodes) | 0.937 | 0.759 | 0.548 |

## Models

All three models share the same input encoder (node features plus random-walk positional encodings), the same block, the same readouts and the same 2-layer MLP head. They differ only in the convolution:

- **GCN⁺**: `GCNConv`, a degree-normalised average over the neighbours
- **GIN⁺**: `GINConv`, a sum over the neighbours followed by an MLP (as powerful as the 1-WL test)
- **GraphGPS**: a local GIN branch plus global multi-head attention in every layer, added together

Each block is conv → BatchNorm → ReLU → dropout → residual → feed-forward layer. BatchNorm, dropout, the residual, the FFN and the positional encoding can each be switched off, which we use for the ablations. GraphGPS has two extra switches: no attention (which leaves a GIN⁺ block) and no local branch (which leaves a plain Transformer).

The readout is a hyperparameter: mean, max, sum, SAGPool, DiffPool and MinCutPool on every dataset, plus a degree-wise mean on FRANKENSTEIN (atoms with ≤1, 2 and ≥3 bonds averaged separately).

## Training and hyperparameter search

- Adam, cross-entropy, batch size 64, at most 200 epochs, early stopping after 30 epochs without improvement in validation accuracy, gradient clipping at 5.
- Every notebook first trains a "plain" reference model: 2 layers of width 64, mean readout, dropout 0.5, learning rate 1e-2, weight decay 5e-4, and none of the extra components.
- Random search over 30 settings from the grid below, each trained with 3 seeds and ranked by mean validation accuracy. The extra components stay on during the search.

| Hyperparameter | Values |
|---|---|
| width | 32, 64, 128 |
| layers | 1, 2, 3, 4 |
| dropout | 0, 0.1, 0.2, 0.5 |
| readout | mean, max, sum, SAGPool, DiffPool, MinCutPool, degree-wise mean (FRANKENSTEIN only) |
| learning rate | 1e-3, 3e-3, 1e-2 |
| weight decay | 0, 1e-5, 1e-4 |
| attention heads (GraphGPS only) | 2, 4 |

- The best setting is retrained with 10 new seeds (100–109). We report the mean ± std of test accuracy (the main metric), macro-F1 and ROC-AUC. Ablations and readout comparisons use 5 seeds; depth and dropout sweeps use 3.
- On PROTEINS the best validation score is 3.9–6.8 points higher than the test score, because the validation set is small. On UPFD the gap is at most 0.5 points.
- In total the nine notebooks ran for 1,162 GPU minutes (about 19.4 hours on a Kaggle T4) and trained about 2,000 models.

## Milestone 2: results

Test accuracy (mean ± std over 10 seeds):

| Dataset | GCN⁺ | GIN⁺ | GraphGPS | Best simple baseline |
|---|---|---|---|---|
| UPFD Gossipcop | 0.970 ± 0.002 | **0.972 ± 0.003** | 0.971 ± 0.005 | 0.937 |
| PROTEINS | 0.756 ± 0.022 | 0.761 ± 0.025 | **0.778 ± 0.016** | 0.759 |
| FRANKENSTEIN | 0.730 ± 0.017 | 0.720 ± 0.020 | **0.733 ± 0.015** | 0.576 |

- **UPFD**: the three models are practically tied, and all three are more than 3 points above the news-only baseline. GIN⁺ has the best AUC (0.993) with only 12,755 parameters.
- **PROTEINS**: GraphGPS is the best model. It is the only one that clearly beats the bag-of-nodes baseline.
- **FRANKENSTEIN**: GraphGPS and GCN⁺ are tied. The plain GCN and plain GraphGPS stay at the majority rate (0.553 and 0.554), and the extra components and the degree-wise mean readout add about 18 points.
- **Without edges** (each tuned GNN retrained with A = I):

  | Dataset | Without edges | Full graph |
  |---|---|---|
  | UPFD | 0.975–0.979 | 0.970–0.972 |
  | PROTEINS | 0.716–0.782 | 0.756–0.778 |
  | FRANKENSTEIN | 0.550–0.572 | 0.720–0.733 |

  The edges are not needed on UPFD, help some models on PROTEINS, and are essential on FRANKENSTEIN.
- **Per class**: on UPFD both classes are recognised equally well. On PROTEINS and FRANKENSTEIN the models lean towards the larger class (enzyme, mutagen). GraphGPS finds the most non-enzymes, which is where its lead on PROTEINS comes from.

## Milestone 3: analyses

UPFD is the largest dataset (5,464 graphs, about 317,000 nodes). We ran five of the six analyses from the brief, all except error analysis by graph topology, for all three models on UPFD and on the other two datasets.

- **Ablation of the components**: removing any single component from GCN⁺ on UPFD costs at most 1 point, but removing all of them costs 19.1 points (20.6 for GraphGPS). Without BatchNorm, GraphGPS drops to 0.551 on UPFD and loses 8.4 points on FRANKENSTEIN. Positional encodings help on FRANKENSTEIN (3.1–6.0 points). On PROTEINS some components even hurt, because of overfitting.
- **Ablation of the inputs**: on UPFD, masking the users' text drops GCN⁺ and GraphGPS to chance (0.501), while masking the article's own text changes almost nothing. On FRANKENSTEIN, removing the bonds drops all models to about the majority rate, while constant features cost at most 4.1 points.
- **Readouts**: max pooling is the best readout for all three models on UPFD. DiffPool and MinCutPool win in only one of nine cases.
- **Depth**: residual connections keep GCN⁺ and GIN⁺ at 0.973–0.974 even at 16 layers on UPFD. GraphGPS still drops to 0.804 at 16 layers, even with residuals.
- **Visualisation**: t-SNE of the graph embeddings, with misclassified graphs marked. On UPFD the silhouette score rises from 0.149 (raw features) to 0.492–0.515. On PROTEINS only GraphGPS clearly improves it (0.286 vs 0.106).
- **Efficiency**: GraphGPS is the most expensive model everywhere (on UPFD 0.58 s per epoch and 727 MB, against 0.16 s and 354 MB for GIN⁺). On PROTEINS, DiffPool needs 4.6–9.3 times the memory of mean pooling without being more accurate. More parameters never meant higher accuracy.
- **Robustness**: on UPFD, removing half the edges costs at most 3.7 points. On FRANKENSTEIN, removing only 10% of the bonds costs 10–14 points. Feature noise (σ = 0.2) is a problem on UPFD, mainly for GIN⁺ (0.651) and GraphGPS (0.801), while GCN⁺ keeps 0.941.
- **Explainability**: GNNExplainer masks compared with deleting random nodes, plus masking of feature blocks. GraphGPS gets the most faithful explanations on PROTEINS and FRANKENSTEIN. For GCN⁺ the explainer is no better than random. On PROTEINS the explainers prefer helices (47% of all elements, but 59–73% of the top nodes).

## Repository layout

```
UPFD/
  GCNPlus/   gcn_plus_upfd.ipynb       Results/
  GINPlus/   gin_plus_upfd.ipynb       Results/
  GraphGPS/  graphgps_upfd.ipynb       Results/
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
