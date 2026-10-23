import argparse


configs ={
  "edge_list_directory": "data/",
  "model_dir": "model/",
  "output_dir": "output/",
  "feature_file": "data/transaction_features.csv",
  "target_node_type": "TransactionID",
  "labels_path": "data/actual_labels.csv",
  "masked_nodes_path": "data/test_ids.csv",
  "compute_metrics": True,
  "threshold": 0.5,       # fixed threshold used for per-epoch train/val F1 logging (calibrated threshold is found after training)
  "num_of_gpus": 2,
  "optimizer": "adam",
  "lr": 0.001,
  "weight_decay": 0.0005,
  "num_epochs": 100,
  "hidden_channels": 16,
  "num_layers": 3,
  "dropout": 0.2,
  "embedding_dim": 360,
  "batch_size": 1024,
  "base_val": 30,
  "factor": 0.5,  # base and factor to calculate the number of neighbors to sample for each layer in NeighborLoader
  "clip_grad": 1.0,    # max norm for gradient clipping; set 0.0 to disable
  "val_ratio": 0.1,    # fraction of training nodes used for validation (stratified)
  "use_pos_weight": True,  # auto-compute pos_weight from label distribution

  # ---- model structure ----
  "hetero_aggr": "mean",   # how HeteroConv combines messages of different relations: mean | sum
  "use_norm": "layer",     # normalization after each GNN layer: none | layer | batch
  "root_weight": False,    # add separate root (self) weight in SAGEConv (self-loop edge already gives self information)

  # ---- validation ----
  "val_runs": 1,           # number of validation passes per epoch (metrics averaged)

  # ---- learning rate scheduler (ReduceLROnPlateau) ----
  "use_lr_scheduler": True,
  "lr_patience": 5,
  "lr_factor": 0.5,
  "lr_min": 1e-5,
  "scheduler_metric": "val_loss",   # train_loss | val_loss | val_auc | val_f1

  # ---- threshold calibration ----
  "calibrate_threshold": True,
}

# keys of `configs` that define model / graph sampling structure. These are saved with every
# training run and re-used by test.py so the model can be rebuilt exactly.
MODEL_KEYS = [
  "hidden_channels", "num_layers", "dropout", "embedding_dim",
  "batch_size", "base_val", "factor", "val_ratio",
  "hetero_aggr", "use_norm", "root_weight",
]

CHECKPOINT_NAMES = ["best_train_loss", "best_val_loss", "best_val_auc", "best_val_f1"]


def update_configs_from_args(configs, args):

    configs["compute_metrics"] = args.compute_metrics
    configs["threshold"] = args.threshold
    configs["num_of_gpus"] = args.num_of_gpus

    configs["lr"] = args.lr
    configs["weight_decay"] = args.weight_decay
    configs["num_epochs"] = args.num_epochs

    configs["hidden_channels"] = args.hidden_channels
    configs["num_layers"] = args.num_layers
    configs["dropout"] = args.dropout

    configs["embedding_dim"] = args.embedding_dim
    configs["batch_size"] = args.batch_size

    configs["base_val"] = args.base_val
    configs["factor"] = args.factor
    configs["clip_grad"] = args.clip_grad
    configs["val_ratio"] = args.val_ratio
    configs["use_pos_weight"] = not args.disable_pos_weight

    configs["hetero_aggr"] = args.hetero_aggr
    configs["use_norm"] = args.use_norm
    configs["root_weight"] = args.root_weight

    configs["val_runs"] = max(1, args.val_runs)

    configs["use_lr_scheduler"] = not args.disable_lr_scheduler
    configs["lr_patience"] = args.lr_patience
    configs["lr_factor"] = args.lr_factor
    configs["lr_min"] = args.lr_min
    configs["scheduler_metric"] = args.scheduler_metric

    configs["calibrate_threshold"] = not args.disable_calibration

    return configs


def parse_train_args():
    parser = argparse.ArgumentParser(
        description="Train the RGCN model (training phase only; use test.py for testing)."
    )

    parser.add_argument(
        "--compute_metrics",
        type=bool,
        default=configs["compute_metrics"],
        help="Whether to compute evaluation metrics"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=configs["threshold"],
        help="Fixed classification threshold used for per-epoch train/val F1 logging"
    )

    parser.add_argument(
        "--num_of_gpus",
        type=int,
        default=configs["num_of_gpus"],
        help="Number of GPUs to use"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=configs["lr"],
        help="Learning rate"
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=configs["weight_decay"],
        help="Weight decay"
    )

    parser.add_argument(
        "--num_epochs",
        type=int,
        default=configs["num_epochs"],
        help="Number of training epochs"
    )

    parser.add_argument(
        "--hidden_channels",
        type=int,
        default=configs["hidden_channels"],
        help="Hidden layer dimension"
    )

    parser.add_argument(
        "--num_layers",
        type=int,
        default=configs["num_layers"],
        help="Number of GNN layers"
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=configs["dropout"],
        help="Dropout rate"
    )

    parser.add_argument(
        "--embedding_dim",
        type=int,
        default=configs["embedding_dim"],
        help="Dimension of trainable embeddings"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=configs["batch_size"],
        help="Batch size"
    )

    parser.add_argument(
        "--base_val",
        type=int,
        default=configs["base_val"],
        help="First layer neighbors count (for NeighborLoader)"
    )

    parser.add_argument(
        "--factor",
        type=float,
        default=configs["factor"],
        help="Reduction factor for neighbors count per layer (for NeighborLoader)"
    )

    parser.add_argument(
        "--clip_grad",
        type=float,
        default=configs["clip_grad"],
        help="Max norm for gradient clipping. Set to 0.0 to disable."
    )

    parser.add_argument(
        "--val_ratio",
        type=float,
        default=configs["val_ratio"],
        help="Fraction of training nodes to use as validation set (stratified, e.g. 0.1 = 10%%)"
    )

    parser.add_argument(
        "--disable_pos_weight",
        action="store_true",
        default=False,
        help="Disable auto pos_weight. When set, BCEWithLogitsLoss runs unweighted."
    )

    parser.add_argument(
        "--hetero_aggr",
        type=str,
        default=configs["hetero_aggr"],
        choices=["mean", "sum"],
        help="Aggregation used by HeteroConv to combine messages from different relations"
    )

    parser.add_argument(
        "--use_norm",
        type=str,
        default=configs["use_norm"],
        choices=["none", "layer", "batch"],
        help="Normalization applied after each GNN layer"
    )

    parser.add_argument(
        "--root_weight",
        action="store_true",
        default=configs["root_weight"],
        help="Enable separate root (self) weight in SAGEConv (default: off, self-loop edge already used)"
    )

    parser.add_argument(
        "--val_runs",
        type=int,
        default=configs["val_runs"],
        help="Number of validation passes per epoch; metrics are averaged (default 1)"
    )

    parser.add_argument(
        "--disable_lr_scheduler",
        action="store_true",
        default=False,
        help="Disable the ReduceLROnPlateau learning rate scheduler (enabled by default)"
    )

    parser.add_argument(
        "--lr_patience",
        type=int,
        default=configs["lr_patience"],
        help="Epochs without improvement before the LR is reduced"
    )

    parser.add_argument(
        "--lr_factor",
        type=float,
        default=configs["lr_factor"],
        help="Factor by which the LR is multiplied when reduced"
    )

    parser.add_argument(
        "--lr_min",
        type=float,
        default=configs["lr_min"],
        help="Lower bound for the learning rate"
    )

    parser.add_argument(
        "--scheduler_metric",
        type=str,
        default=configs["scheduler_metric"],
        choices=["train_loss", "val_loss", "val_auc", "val_f1"],
        help="Metric monitored by the LR scheduler"
    )

    parser.add_argument(
        "--disable_calibration",
        action="store_true",
        default=False,
        help="Disable post-training threshold calibration (fixed --threshold is stored instead)"
    )

    return parser.parse_known_args()[0]


# backward compatible name
parse_args = parse_train_args


def parse_test_args():
    parser = argparse.ArgumentParser(
        description="Test trained checkpoints on the held-out test set."
    )

    parser.add_argument(
        "--run_id",
        type=str,
        required=True,
        help="Run id printed at the end of training (folder name inside model/)"
    )

    parser.add_argument(
        "--checkpoints",
        type=str,
        default="all",
        help="'all' or comma separated list of: " + ",".join(CHECKPOINT_NAMES)
    )

    parser.add_argument(
        "--test_threshold",
        type=str,
        default="calibrated",
        help="'calibrated' (use threshold saved during training) or a float such as 0.5"
    )

    parser.add_argument(
        "--test_runs",
        type=int,
        default=1,
        help="Number of sampled test passes whose probabilities are averaged (default 1)"
    )

    parser.add_argument(
        "--model_dir",
        type=str,
        default=configs["model_dir"],
        help="Directory containing model/<run_id>"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=configs["output_dir"],
        help="Directory where test reports are written"
    )

    return parser.parse_known_args()[0]
