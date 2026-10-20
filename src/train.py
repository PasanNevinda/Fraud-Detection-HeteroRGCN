import gc

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch_geometric.loader import NeighborLoader

from sklearn.metrics import f1_score

from graph_data import get_edgelists, construct_graph, get_labels, normalize 
from torch_model import HeteroRGCN
from config import configs, update_configs_from_args, parse_args
from utils import compute_and_save_metrics, seed_everything, print_graph_summary

import os
import copy
from datetime import datetime
from tqdm.auto import tqdm



def _get_model(num_node_per_type, data, hyperparameters, in_channels, out_channels, device):
    model = HeteroRGCN(
        num_node_per_type= num_node_per_type,
        metadata = data.metadata(),
        in_channels = in_channels,
        hidden_channels = hyperparameters["hidden_channels"],
        out_channels = out_channels,
        num_layers= hyperparameters["num_layers"],
        embedding_dim= hyperparameters["embedding_dim"],
        dropout= hyperparameters["dropout"]
    )

    return model.to(device)


@torch.no_grad()
def get_predictions(model, loader, device, threshold=0.5):
    """
    Return binary predictions and probabilities for ALL target nodes.
    """
    batch_pbar = tqdm(loader, desc="Getting Predictions", unit="batch")
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    for batch in batch_pbar:
        batch = batch.to(device)
        logits = model(batch)
        batch_size = batch["Target"].batch_size

        probs = torch.sigmoid(logits[:batch_size])
        preds = (probs > threshold).long()

        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(batch["Target"].y[:batch_size].cpu().numpy())

        batch_pbar.set_postfix(batch_size=batch_size)
    
    return np.concatenate(all_labels), np.concatenate(all_preds), np.concatenate(all_probs)




def train(model, optimizer, loss_fn, train_loader, val_loader, test_loader, num_epochs, device, threshold, output_dir, clip_grad=1.0, compute_metrics=True, show_plots=True):

    best_val_f1 = 0.0
    best_state = None

    epoch_losses = []
    epoch_f1s = []
    epoch_val_f1s = []

    epoch_pbar = tqdm(range(num_epochs), desc="Training Epochs", unit="epoch")


    for epoch in epoch_pbar:
        model.train()
        total_loss = 0
        all_train_preds = []
        all_train_labels = []

        batch_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", unit="batch", leave=False)

        for batch in batch_pbar:
            batch = batch.to(device)
            optimizer.zero_grad()

            logits = model(batch)
            
            #get actual seed nodes (target nodes)
            batch_size = batch["Target"].batch_size

            loss = loss_fn(logits[:batch_size], batch["Target"].y[:batch_size])
            loss.backward()
            if clip_grad > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)
            optimizer.step()
            total_loss += loss.item()

            probs = torch.sigmoid(logits[:batch_size]).detach().cpu()
            preds = (probs > threshold).long()

            all_train_preds.append(preds)
            all_train_labels.append(batch["Target"].y[:batch_size].cpu())

            batch_pbar.set_postfix(batch_loss=f"{loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        y_true_train = torch.cat(all_train_labels).numpy()
        y_pred_train = torch.cat(all_train_preds).numpy()
        f1_train = f1_score(y_true_train, y_pred_train, zero_division=0)

        # print(f"Number of train samples in epoch (for verification) {epoch+1}: {len(y_true_train)}")

        # --- Validation F1 (no gradient) ---
        model.eval()
        val_preds_all, val_labels_all = [], []
        with torch.no_grad():
            for val_batch in val_loader:
                val_batch = val_batch.to(device)
                val_logits = model(val_batch)
                val_bs = val_batch["Target"].batch_size
                val_probs = torch.sigmoid(val_logits[:val_bs])
                val_preds = (val_probs > threshold).long()
                val_preds_all.append(val_preds.cpu())
                val_labels_all.append(val_batch["Target"].y[:val_bs].cpu())
        val_f1 = f1_score(
            torch.cat(val_labels_all).numpy(),
            torch.cat(val_preds_all).numpy(),
            zero_division=0
        )

        epoch_losses.append(avg_loss)
        epoch_f1s.append(f1_train)
        epoch_val_f1s.append(val_f1)

        # Print metrics after every epoch
        print(f"epoch {epoch+1} - loss={avg_loss:.4f} | train_f1={f1_train:.4f} | val_f1={val_f1:.4f}")

        epoch_pbar.set_postfix(
            loss=f"{avg_loss:.4f}",
            train_f1=f"{f1_train:.4f}",
            val_f1=f"{val_f1:.4f}"
        )

        # Checkpoint on best validation F1 (research standard)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            print(f"  ✓ New best val_f1={val_f1:.4f} — checkpoint saved")

    model.load_state_dict(best_state)

    run_id = None
    
    if compute_metrics:
        train_labels, train_preds, train_probs = get_predictions(model, train_loader, device, threshold)
        test_labels, test_preds, test_probs = get_predictions(model, test_loader, device, threshold)

        run_id = compute_and_save_metrics(
                epoch_losses=epoch_losses,
                epoch_f1s=epoch_f1s,
                epoch_val_f1s=epoch_val_f1s,
                train_y_true=train_labels,
                train_y_pred=train_preds,
                train_y_proba=train_probs,
                test_y_true=test_labels,
                test_y_pred=test_preds,
                test_y_proba=test_probs,
                output_dir=output_dir,
                show_plots=show_plots
            )

    return model, run_id




if __name__ == "__main__":

    # target_node_type => TransactionID

    seed_everything(42)

    args = parse_args()
    configs = update_configs_from_args(configs, args)
    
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

    # Split train_mask → train + val (seeded for reproducibility)
    train_indices = train_mask.nonzero(as_tuple=True)[0]
    n_val = int(len(train_indices) * configs["val_ratio"])
    perm = torch.randperm(len(train_indices), generator=torch.Generator().manual_seed(42))
    val_idx   = train_indices[perm[:n_val]]
    train_idx = train_indices[perm[n_val:]]
    val_mask   = torch.zeros(train_mask.size(0), dtype=torch.bool)
    train_mask = torch.zeros(train_mask.size(0), dtype=torch.bool)
    val_mask[val_idx]   = True
    train_mask[train_idx] = True
    print(f"Val/Train split  |  train: {train_mask.sum():,}  |  val: {val_mask.sum():,}")

    data["Target"].y = labels

    
    total_nodes = sum(data[n].num_nodes for n in data.node_types)
    total_edges = sum(
        data[e].edge_index.shape[1]
        for e in data.edge_types
        if hasattr(data[e], "edge_index")
    )
    # summery
    print(f"\nGraph Summary-------------")
    print(f"    Total Nodes: {total_nodes}")
    print(f"    Total edges: {total_edges}")
    print(f"    Feature dim: {data["Target"].x.shape[1]}")
    print(f"    Train nodes : {int(train_mask.sum())}")
    print(f"    Test nodes : {int(test_mask.sum())}\n")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    base = configs["base_val"]           # neighbors at first hop
    factor = configs["factor"]        # multiply by factor for each successive hop
    L = configs["num_layers"]

    schedule = [max(1, int(base * (factor ** i))) for i in range(L)]
    # Example: base=30, factor=0.5 → [30, 15, 7, 3] for L=4

    num_neighbors = {
        edge_type: schedule for edge_type in data.edge_types
    }

    train_loader = NeighborLoader(
        data=data,
        num_neighbors=num_neighbors,
        input_nodes=("Target", train_mask),
        batch_size=configs["batch_size"],
        shuffle=True,
    )

    val_loader = NeighborLoader(
        data=data,
        num_neighbors=num_neighbors,
        input_nodes=("Target", val_mask),
        batch_size=configs["batch_size"],
        shuffle=False,
    )

    test_loader = NeighborLoader(
        data=data,
        num_neighbors=num_neighbors,
        input_nodes=("Target", test_mask),
        batch_size=configs["batch_size"],
        shuffle=False,
    )


    in_channels = data["Target"].x.shape[1]
    out_channels = 1
    num_node_per_type = {ntype: data[ntype].num_nodes for ntype in data.node_types if ntype != "Target"}

    model = _get_model(num_node_per_type, data, configs, in_channels, out_channels, device)
    print(f"\n\nModdel initialized:\n {model}\n")

    # Auto-compute pos_weight from training label distribution (research standard)
    # Disable with: python src/train.py --disable_pos_weight
    if configs["use_pos_weight"]:
        train_labels_np = labels[train_mask].numpy()
        n_neg = (train_labels_np == 0).sum()
        n_pos = (train_labels_np == 1).sum()
        auto_pos_weight = n_neg / n_pos
        print(f"\nClass balance  |  non-fraud: {n_neg:,}  |  fraud: {n_pos:,}  |  auto pos_weight: {auto_pos_weight:.2f}")
        pw = torch.tensor([auto_pos_weight], dtype=torch.float32).to(device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        print("\npos_weight disabled — using unweighted BCEWithLogitsLoss")
        loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=configs["lr"], weight_decay=configs["weight_decay"])

    print("Starting Training.....")

    best_model, run_id = train(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_epochs=configs["num_epochs"],
        device=device,
        threshold=configs["threshold"],
        output_dir=configs["output_dir"],
        clip_grad=configs["clip_grad"],
        compute_metrics=True,
        show_plots=True
    )

    folder_id = run_id if run_id else datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    model_dir = os.path.join(configs["model_dir"], folder_id)
    os.makedirs(model_dir, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(model_dir, "model_weight.pth"  ))


