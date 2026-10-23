import gc

import numpy as np
import torch

from torch_geometric.loader import NeighborLoader

from graph_data import get_edgelists, construct_graph, get_labels, normalize
from torch_model import HeteroRGCN
from utils import print_graph_summary


def stratified_val_split(train_mask, labels, val_ratio, seed=42):
    """
    Split the training nodes into train / val so that BOTH keep the original fraud rate.
    Fraud and non-fraud nodes are split separately (same ratio each), with a seeded generator.
    """
    train_indices = train_mask.nonzero(as_tuple=True)[0]
    y = labels[train_indices]

    fraud_idx = train_indices[y == 1]
    nonfraud_idx = train_indices[y == 0]

    g = torch.Generator().manual_seed(seed)
    fraud_perm = torch.randperm(len(fraud_idx), generator=g)
    nonfraud_perm = torch.randperm(len(nonfraud_idx), generator=g)

    n_val_fraud = int(len(fraud_idx) * val_ratio)
    n_val_nonfraud = int(len(nonfraud_idx) * val_ratio)

    val_idx = torch.cat([fraud_idx[fraud_perm[:n_val_fraud]], nonfraud_idx[nonfraud_perm[:n_val_nonfraud]]])
    train_idx = torch.cat([fraud_idx[fraud_perm[n_val_fraud:]], nonfraud_idx[nonfraud_perm[n_val_nonfraud:]]])

    n = train_mask.size(0)
    val_mask = torch.zeros(n, dtype=torch.bool)
    new_train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask[val_idx] = True
    new_train_mask[train_idx] = True

    print(f"Val/Train split  |  train: {int(new_train_mask.sum()):,}  |  val: {int(val_mask.sum()):,}")
    print(f"Original train fraud rate: {y.mean().item():.4%}  |  "
          f"New train fraud rate: {labels[train_idx].mean().item():.4%}  |  "
          f"Val fraud rate: {labels[val_idx].mean().item():.4%}")

    return new_train_mask, val_mask


def prepare_data(configs):
    """
    Build graph, normalize features, load labels and create train / val / test masks.
    Shared by train.py and test.py so both phases see exactly the same data.
    """
    edge_files = get_edgelists(configs["edge_list_directory"])

    data, original_node_to_id = construct_graph(edge_files, configs["feature_file"], configs["target_node_type"])

    del edge_files
    gc.collect()

    print_graph_summary(data=data)

    mean, std, x_norm = normalize(data["Target"].x)
    data["Target"].x = x_norm
    print(f"\n\nTarget (Transacion) feature normalization....")

    labels, train_mask, test_mask = get_labels(
        original_node_to_id["Target"],
        data["Target"].num_nodes,
        configs["target_node_type"],
        configs["labels_path"],
        configs["masked_nodes_path"]
    )

    print(f"\nLabels loaded (Transaction)  |  train nodes: {int(train_mask.sum()):,}  |  test nodes: {int(test_mask.sum()):,}")

    del original_node_to_id
    gc.collect()

    labels = torch.from_numpy(labels).float()
    test_mask = torch.from_numpy(test_mask).bool()
    train_mask = torch.from_numpy(train_mask).bool()

    train_mask, val_mask = stratified_val_split(train_mask, labels, configs["val_ratio"], seed=42)

    data["Target"].y = labels

    total_nodes = sum(data[n].num_nodes for n in data.node_types)
    total_edges = sum(
        data[e].edge_index.shape[1]
        for e in data.edge_types
        if hasattr(data[e], "edge_index")
    )
    print(f"\nGraph Summary-------------")
    print(f"    Total Nodes: {total_nodes}")
    print(f"    Total edges: {total_edges}")
    print(f"    Feature dim: {data['Target'].x.shape[1]}")
    print(f"    Train nodes : {int(train_mask.sum())}")
    print(f"    Val nodes : {int(val_mask.sum())}")
    print(f"    Test nodes : {int(test_mask.sum())}\n")

    return data, labels, train_mask, val_mask, test_mask


def get_neighbor_schedule(configs):
    base = configs["base_val"]           # neighbors at first hop
    factor = configs["factor"]           # multiply by factor for each successive hop
    L = configs["num_layers"]
    # Example: base=30, factor=0.5 -> [30, 15, 7, 3] for L=4
    return [max(1, int(base * (factor ** i))) for i in range(L)]


def build_loaders(data, train_mask, val_mask, test_mask, configs):
    schedule = get_neighbor_schedule(configs)

    num_neighbors = {
        edge_type: schedule for edge_type in data.edge_types
    }

    def _loader(mask, shuffle):
        return NeighborLoader(
            data=data,
            num_neighbors=num_neighbors,
            input_nodes=("Target", mask),
            batch_size=configs["batch_size"],
            shuffle=shuffle,
        )

    train_loader = _loader(train_mask, True)
    val_loader = _loader(val_mask, False)
    test_loader = _loader(test_mask, False)

    return train_loader, val_loader, test_loader, schedule


def get_model(data, configs, device):
    in_channels = data["Target"].x.shape[1]
    out_channels = 1
    num_node_per_type = {ntype: data[ntype].num_nodes for ntype in data.node_types if ntype != "Target"}

    model = HeteroRGCN(
        num_node_per_type=num_node_per_type,
        metadata=data.metadata(),
        in_channels=in_channels,
        hidden_channels=configs["hidden_channels"],
        out_channels=out_channels,
        num_layers=configs["num_layers"],
        embedding_dim=configs["embedding_dim"],
        dropout=configs["dropout"],
        use_norm=configs["use_norm"],
        hetero_aggr=configs["hetero_aggr"],
        root_weight=configs["root_weight"],
    )

    return model.to(device)


@torch.no_grad()
def predict_runs(model, loader, device, runs=1, loss_fn=None):
    """
    Run `loader` `runs` times (neighbor sampling is random, so every run differs).
    Returns: labels (np.ndarray), list of probability arrays (one per run), list of losses (one per run,
    empty if loss_fn is None). Seed nodes keep the same order in every run so runs can be averaged.
    """
    model.eval()
    labels_out = None
    probs_runs, loss_runs = [], []

    for _ in range(runs):
        logits_all, labels_all = [], []
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            bs = batch["Target"].batch_size
            logits_all.append(logits[:bs].detach().cpu())
            labels_all.append(batch["Target"].y[:bs].cpu())

        logits_cat = torch.cat(logits_all)
        labels_cat = torch.cat(labels_all)

        probs_runs.append(torch.sigmoid(logits_cat).numpy())
        if loss_fn is not None:
            loss_runs.append(loss_fn(logits_cat.to(device), labels_cat.to(device)).item())
        if labels_out is None:
            labels_out = labels_cat.numpy()

    return labels_out, probs_runs, loss_runs
