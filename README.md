# Financial Fraud Detection using Heterogeneous Graph Neural Networks (HeteroRGCN)

End-to-end fraud detection on the **IEEE-CIS Fraud Detection** dataset. Transactions and the entities they share (cards, addresses, e-mail domains, devices, identity fields) form a **heterogeneous graph**; a relational GraphSAGE network (`HeteroRGCN`, PyTorch Geometric) classifies each transaction node as fraud / not fraud.

Training and testing are **two separate phases**:

```
python src/train.py ...     ->  model/<run_id>/  (4 best checkpoints + thresholds)   output/<run_id>/ (curves, logs)
python src/test.py --run_id <run_id>  ->  output/<run_id>/test_<checkpoint>/ (metrics, ROC, PR) + test_summary.txt
```

---

## 1. Idea

Fraudsters reuse cards, devices, e-mail domains and addresses. A tabular model sees each transaction alone; a graph model lets information flow:

```
Transaction A -- card1 value --> Transaction B
```

If A is fraud, B (same card / device / address) receives a risk signal through message passing.

## 2. Data & Graph

| Item | Value |
|---|---|
| Transactions (target nodes, type `Target`) | 590,540, 390 features each |
| Entity node types | 51 (`card1-6`, `ProductCD`, `addr1/2`, `P/R_emaildomain`, `id_01-38`, `DeviceType`, `DeviceInfo`) |
| Total nodes / directed edges | 726,345 / 19,518,802 |
| Relation types | 103 (51 x 2 directions + 1 self-loop on `Target`) |
| Fraud rate | ~3.5 % (strong class imbalance) |
| Split | last 20 % of transactions = **test** (`data/test_ids.csv`); first 80 % = train, from which a **stratified** 10 % becomes **validation** (same fraud rate as train) |

Edge files (`data/transaction-<attr>_edges.csv`) are produced by `notebooks/02_process_data_for_graph_creation.ipynb`: one file per attribute with rows `(TransactionID, value)`. Each unique value becomes an entity node.

Transaction features: all numeric columns except `isFraud`, `TransactionDT` and the attributes turned into nodes; `M1-M9` one-hot encoded; missing values -> 0; `TransactionAmt` -> `log10`; then z-score normalised.

## 3. Model (`src/torch_model.py`)

```
Transaction features (390) --Linear--> 128/360 dims ─┐
Entity nodes -- nn.Embedding (trainable, per type) ──┤   (embedding_dim)
                                                      v
        ┌── RGCN layer 1: 103 SAGEConv (one per relation) -> HeteroConv(mean|sum) -> Norm -> LeakyReLU -> Dropout
        ├── RGCN layer 2: same, hidden_channels -> hidden_channels
        └── RGCN layer 3: same -> Norm
                                                      v
                     Target node vector (hidden_channels) --Linear--> 1 logit --sigmoid--> fraud probability
```

Key points:
- **Entity embeddings**: entity nodes have no raw features, so every entity (a card value, a device...) gets a learned vector.
- **One SAGEConv per relation** (relational GCN idea): each relation type learns its own weights; neighbours inside a relation are averaged (`aggr="mean"`).
- **`--hetero_aggr`**: how messages from *different* relations are combined at a node. `mean` (default) keeps activation scale independent of how many relations a node has; `sum` is the old behaviour.
- **Self information**: a self-loop edge on `Target` is in the graph, so a transaction already sees its own features. `--root_weight` adds an additional dedicated self-weight inside SAGEConv (off by default).
- **Normalisation** (`--use_norm`): `layer` (default, per-node, safe for tiny node types), `batch` (separate BatchNorm per node type), `none`.
- **Mini-batches**: `NeighborLoader` samples neighbours per hop (`base_val=30`, `factor=0.5` -> `[30, 15, 7]` for 3 layers). Only the seed transactions (first `batch_size` nodes) are used for loss / metrics.
- **Class imbalance**: `BCEWithLogitsLoss(pos_weight = #non-fraud / #fraud)` computed automatically from the training nodes (disable with `--disable_pos_weight`).

## 4. Training phase (`src/train.py`)

Each epoch: train pass -> validation (`--val_runs` passes, metrics averaged) -> checkpoint check -> LR scheduler step.

Printed before training: learning rate, weight decay, dropout, dims, norm, aggregation, scheduler on/off and its settings, `pos_weight`, split sizes and fraud rates, neighbours per layer, number of parameters, run id.

Logged per epoch: `loss | val_loss | train_f1 | val_f1 | val_auc | lr`.

**Four best checkpoints** (each saved to disk the moment it improves):

| File | Selected by |
|---|---|
| `best_train_loss.pth` | lowest training loss |
| `best_val_loss.pth` | lowest validation loss |
| `best_val_auc.pth` | highest validation ROC-AUC |
| `best_val_f1.pth` | highest validation F1 (at fixed `--threshold`) |

**LR scheduler**: `ReduceLROnPlateau`, **on by default**, watches `val_loss` (`--scheduler_metric` to change), multiplies LR by `--lr_factor` after `--lr_patience` epochs without improvement, never below `--lr_min`. Disable with `--disable_lr_scheduler`.

**Threshold calibration** (after training, per checkpoint): sweeps thresholds 0.05-0.95 (step 0.01) on the validation set and stores the one with the best F1 in `thresholds.json`. The threshold affects only F1 / precision / recall / confusion matrix - **never the loss, ROC-AUC or PR-AUC, and never the training**. Disable with `--disable_calibration`.

Final printout: a table with epoch, criterion value, **best threshold**, val F1 at that threshold and val AUC for each checkpoint, plus the ready-to-copy test command.

Files written:
```
model/<run_id>/best_train_loss.pth  best_val_loss.pth  best_val_auc.pth  best_val_f1.pth
model/<run_id>/run_config.json      (everything test.py needs to rebuild the model)
model/<run_id>/thresholds.json      (calibrated threshold per checkpoint)
output/<run_id>/training_curves.png  train_log.txt
```

## 5. Testing phase (`src/test.py`)

Rebuilds the identical graph / split / model from `run_config.json`, loads the requested checkpoints, evaluates on the **test set** and writes per checkpoint `metrics.txt` (Accuracy, Precision, Recall, F1, ROC-AUC, Average Precision, confusion matrix), ROC and PR plots in `output/<run_id>/test_<checkpoint>/`, and a comparison table `output/<run_id>/test_summary.txt`.

---

## 6. Setup

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
pip install -r requirements.txt     # on GPU machines install torch / torch-scatter / torch-sparse matching your CUDA first
```

Data preparation (once): run `notebooks/00_setup.ipynb` (download dataset), `01_EDA.ipynb` (optional), `02_process_data_for_graph_creation.ipynb` (creates everything in `data/`). `data/` is excluded from git because of file size.

### Kaggle / Colab
Use **`notebooks/fraud-detection-v4.ipynb`**: clones this repo from GitHub, links the `data/` Kaggle dataset, installs dependencies, then runs train and test cells.

## 7. How to run

Run from the repository root (paths such as `data/` are relative).

```bash
# 1) train (defaults)
python src/train.py

# 2) train with your settings
python src/train.py --embedding_dim 128 --hidden_channels 64 --num_epochs 100 --val_runs 2

# 3) test all four checkpoints with their calibrated thresholds
python src/test.py --run_id 2026_10_21_19_41_18
```

In a notebook use `%run src/train.py <args>` and `%run src/test.py --run_id <id>`.

### Typical experiments
```bash
python src/train.py --use_norm batch --hetero_aggr sum            # compare normalisation / aggregation
python src/train.py --disable_lr_scheduler --lr 0.0005            # fixed learning rate
python src/train.py --scheduler_metric val_auc --lr_patience 8    # scheduler watches AUC
python src/train.py --disable_pos_weight                          # unweighted loss
python src/train.py --use_norm none --root_weight                 # no norm + extra self weight
python src/test.py --run_id <id> --checkpoints best_val_auc,best_val_f1
python src/test.py --run_id <id> --test_threshold 0.3             # your own threshold
python src/test.py --run_id <id> --test_runs 3                    # average 3 sampled passes
```

## 8. Command line reference

### `src/train.py`

| Argument | Default | Description |
|---|---|---|
| `--lr` | 0.001 | learning rate (Adam) |
| `--weight_decay` | 0.0005 | L2 regularisation |
| `--num_epochs` | 100 | training epochs |
| `--batch_size` | 1024 | seed transactions per mini-batch |
| `--clip_grad` | 1.0 | gradient clipping max-norm (`0` = off) |
| `--embedding_dim` | 360 | dim of entity embeddings / projected transaction features |
| `--hidden_channels` | 16 | GNN hidden size |
| `--num_layers` | 3 | number of GNN layers (hops) |
| `--dropout` | 0.2 | dropout between layers |
| `--use_norm` | `layer` | `none` \| `layer` \| `batch` |
| `--hetero_aggr` | `mean` | `mean` \| `sum` (combine relations) |
| `--root_weight` | off (flag) | extra self weight in SAGEConv |
| `--base_val` | 30 | neighbours sampled at hop 1 |
| `--factor` | 0.5 | neighbour decay per hop (`[30, 15, 7]`) |
| `--val_ratio` | 0.1 | share of train nodes used as validation (stratified) |
| `--val_runs` | 1 | validation passes per epoch, metrics averaged |
| `--threshold` | 0.5 | fixed threshold for the per-epoch F1 numbers |
| `--disable_pos_weight` | off (flag) | unweighted loss |
| `--disable_lr_scheduler` | off (flag) | switch LR scheduler off (on by default) |
| `--scheduler_metric` | `val_loss` | `train_loss` \| `val_loss` \| `val_auc` \| `val_f1` |
| `--lr_patience` | 5 | epochs without improvement before LR drop |
| `--lr_factor` | 0.5 | LR multiplier on drop |
| `--lr_min` | 1e-5 | smallest allowed LR |
| `--disable_calibration` | off (flag) | skip threshold sweep (stores `--threshold`) |

`--compute_metrics` and `--num_of_gpus` exist for compatibility but are not used.

### `src/test.py`

| Argument | Default | Description |
|---|---|---|
| `--run_id` | **required** | run folder name in `model/` (printed at end of training) |
| `--checkpoints` | `all` | `all` or comma list of `best_train_loss,best_val_loss,best_val_auc,best_val_f1` |
| `--test_threshold` | `calibrated` | `calibrated` (per-checkpoint value from training) or a number like `0.35` |
| `--test_runs` | 1 | sampled test passes whose probabilities are averaged |
| `--model_dir` | `model/` | where runs are stored |
| `--output_dir` | `output/` | where reports are written |

Model hyper-parameters are **not** passed to `test.py`; they are loaded from `model/<run_id>/run_config.json`.

## 9. Reading the results

- **ROC-AUC / Average Precision**: threshold-independent ranking quality. Average Precision is the more informative one with ~3.5 % fraud.
- **F1 / Precision / Recall / confusion matrix**: depend on the threshold. Lower threshold = more fraud caught (higher recall) but more false alarms.
- Neighbour sampling is random, so metrics vary slightly between passes. `--val_runs` / `--test_runs` average this noise out.
- Compare the four checkpoints in `test_summary.txt`; `best_val_auc` is usually the most stable choice.

## 10. Repository structure

```
├── notebooks/
│   ├── 00_setup.ipynb  01_EDA.ipynb  02_process_data_for_graph_creation.ipynb
│   ├── fraud-detection-v4.ipynb   # current runner (GitHub clone, train + test)
│   └── 03_run.ipynb, fraud-detection-v1/v2.ipynb, Untitled0.ipynb   # older runners / prototype
├── src/
│   ├── config.py          # defaults + CLI parsers (train / test)
│   ├── graph_data.py      # edge lists -> HeteroData, features, labels, masks
│   ├── data_pipeline.py   # shared data prep, stratified split, loaders, model builder, prediction passes
│   ├── torch_model.py     # HeteroRGCN
│   ├── train.py           # training phase
│   ├── test.py            # testing phase
│   └── utils.py           # metrics, threshold search, plots, banners
├── data/  model/  output/ # generated (large files git-ignored)
├── requirements.txt
└── .gitignore
```
