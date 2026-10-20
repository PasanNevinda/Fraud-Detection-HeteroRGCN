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
  "threshold": 0.5,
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
  "val_ratio": 0.1,    # fraction of training nodes used for validation
  "use_pos_weight": True,  # auto-compute pos_weight from label distribution
}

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

    return configs


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the RGCN model."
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
        help="Classification threshold"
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
        help="Fraction of training nodes to use as validation set (e.g. 0.1 = 10%%)"
    )

    parser.add_argument(
        "--disable_pos_weight",
        action="store_true",
        default=False,
        help="Disable auto pos_weight. When set, BCEWithLogitsLoss runs unweighted."
    )

    return parser.parse_known_args()[0]


