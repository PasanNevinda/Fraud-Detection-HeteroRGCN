# Financial Fraud Detection using Heterogeneous Graph Neural Networks (HeteroRGCN)

An end-to-end deep learning research pipeline for financial fraud detection on the **IEEE-CIS Fraud Detection** dataset using **Heterogeneous Relational Graph Convolutional Networks (HeteroRGCN)** implemented in **PyTorch Geometric (PyG)**.

---

## 📌 Problem Overview & Motivation

Traditional fraud detection models treat transactions as independent tabular records. However, in financial fraud, fraudsters frequently share synthetic identities, payment cards, IP addresses, email domains, and device fingerprints across multiple operations.

By representing transactions and entities in a **Heterogeneous Bipartite Graph**, relational graph convolutions propagate information between connected transactions via shared entity nodes. This enables the model to identify coordinated fraud rings and subtle behavioral patterns that standard tabular models miss.

---

## 🏗️ Graph Topology

- **Target Nodes (`Target`)**: 590,540 transaction nodes with 390 continuous and one-hot encoded features.
- **Entity Nodes**: 135,805 entity nodes across 51 attribute types:
  - **Transaction attributes**: `card1`-`card6`, `ProductCD`, `addr1`, `addr2`, `P_emaildomain`, `R_emaildomain`
  - **Identity attributes**: `id_01`-`id_38`, `DeviceType`, `DeviceInfo`
- **Total Nodes**: 726,345
- **Total Directed Edges**: 19,518,802 across 103 relation types (51 bidirectional entity pairs + 1 self-loop on Target).

---

## 🧠 Model Architecture (`HeteroRGCN`)

1. **Trainable Entity Embeddings**: Non-target entities are assigned learned embeddings (`nn.Embedding(count, embedding_dim)`).
2. **Feature Projection**: Linear projection mapping 390-dimensional transaction features to the latent embedding dimension.
3. **Multi-Relational Graph Convolutions**: A stack of `RGCNLayer`s utilizing `HeteroConv` wrapped with `SAGEConv` (mean aggregation) across all 103 relations with LeakyReLU non-linearities.
4. **Classifier Head**: Linear projection on Target node representations to predict fraud probability via `BCEWithLogitsLoss`.
5. **Scalable Sampling**: Mini-batch neighborhood sampling using `NeighborLoader` with an exponential decay schedule (`[30, 15, 7]`).

---

## 📁 Repository Structure

```
├── notebooks/
│   ├── 00_setup.ipynb                       # Colab environment setup & Kaggle dataset download
│   ├── 01_EDA.ipynb                         # Exploratory Data Analysis & fraud rate statistics
│   ├── 02_process_data_for_graph_creation.ipynb # Feature engineering & bipartite edge generation
│   ├── 03_run.ipynb                         # Training execution notebook
│   └── Untitled0.ipynb                      # Prototype notebook for graph construction
├── src/
│   ├── config.py                            # Central hyperparameters & CLI argument parser
│   ├── graph_data.py                        # Graph construction, dynamic node indexing, normalization
│   ├── torch_model.py                       # HeteroRGCN neural network architecture
│   ├── train.py                             # Mini-batch training loop, checkpointing & evaluation
│   └── utils.py                             # Evaluation metrics, ROC-AUC, PR-AUC, and plotting
├── data/                                    # Processed graph files (.gitignore tracked)
├── model/                                   # Saved model checkpoints
├── output/                                  # Metric summaries and diagnostic plots
├── requirements.txt                         # Python dependencies
└── .gitignore                               # Large dataset exclusions
```

---

## 🚀 Getting Started

### 1. Installation

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
```

> **Note for PyG dependencies**: Ensure `torch-scatter` and `torch-sparse` match your PyTorch and CUDA versions.

### 2. Data Preparation

1. Download IEEE-CIS dataset into `ieee-dir/` using `notebooks/00_setup.ipynb`.
2. Run `notebooks/02_process_data_for_graph_creation.ipynb` to generate `data/transaction_features.csv` and all 52 edge CSV files.

### 3. Training the Model

Run the training pipeline from the command line:

```bash
python src/train.py --embedding_dim 128 --num_epochs 10 --batch_size 1024 --lr 0.01
```

Evaluation curves (loss, ROC, PR curves) and numerical metrics will be automatically saved in `output/run_<timestamp>/`.
