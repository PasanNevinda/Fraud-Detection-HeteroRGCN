import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
import torch_geometric
from datetime import datetime
from collections import defaultdict
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)


def _create_run_dir(base_output_dir):
    """Create a timestamped run directory and return its path."""
    run_id = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    run_dir = os.path.join(base_output_dir, f"run_{run_id}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir, run_id


def _plot_loss_curve(epoch_losses, epoch_f1s, epoch_val_f1s, run_dir, show=True):
    """Plot and save training loss + train F1 + val F1 curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epoch_losses, marker='o', color='red')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True)

    ax2.plot(epoch_f1s,     marker='o', color='blue',   label='Train F1')
    ax2.plot(epoch_val_f1s, marker='s', color='orange', label='Val F1')
    ax2.set_title('F1 Score (Train vs Val)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('F1')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    path = os.path.join(run_dir, "loss_curve.png")
    plt.savefig(path, dpi=120)
    
    if show:
        plt.show()
    else:
        plt.close()
    print(f"Loss curve saved to {path}")


def _plot_roc_curve(y_true, y_proba, run_dir, label="Test", show=True):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve ({label})')
    plt.legend(loc="lower right")
    plt.grid(True)

    path = os.path.join(run_dir, f"roc_curve_{label.lower()}.png")
    plt.savefig(path, dpi=120)
    if show:
        plt.show()
    else:
        plt.close()
    print(f"ROC curve saved to {path}")


def _plot_pr_curve(y_true, y_proba, run_dir, label="Test", show=True):
    """Plot and save Precision‑Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color='darkorange', lw=2,
             label=f'PR curve (AP = {ap:.2f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision‑Recall Curve ({label})')
    plt.legend(loc="lower right")
    plt.grid(True)

    path = os.path.join(run_dir, f"pr_curve_{label.lower()}.png")
    plt.savefig(path, dpi=120)
    if show:
        plt.show()
    else:
        plt.close()
    print(f"PR curve saved to {path}")


def compute_and_save_metrics(
        epoch_losses,
        epoch_f1s,
        epoch_val_f1s,
        train_y_true, train_y_pred, train_y_proba,
        test_y_true, test_y_pred, test_y_proba,
        output_dir,
        show_plots=True
):
    """
    Compute all metrics, plots, and save everything in a new run folder.

    Parameters
    ----------
    epoch_losses   : list of training losses per epoch
    epoch_f1s      : list of training F1 scores per epoch
    epoch_val_f1s  : list of validation F1 scores per epoch
    train_y_true   : array of true labels (training set)
    train_y_pred   : array of predicted labels (training set)
    train_y_proba  : array of predicted probabilities (training set)
    test_y_true    : array of true labels (test set)
    test_y_pred    : array of predicted labels (test set)
    test_y_proba   : array of predicted probabilities (test set)
    output_dir     : base directory where a run folder will be created
    """
    # 1. Create unique run directory
    run_dir, run_id = _create_run_dir(output_dir)

    # 2. Save loss + F1 curves
    _plot_loss_curve(epoch_losses, epoch_f1s, epoch_val_f1s, run_dir, show=show_plots)

    # 3. Compute scalar metrics for both sets
    def metrics_dict(y_true, y_pred, y_proba):
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_true, y_proba),
            "Avg Precision": average_precision_score(y_true, y_proba),
        }

    train_metrics = metrics_dict(train_y_true, train_y_pred, train_y_proba)
    test_metrics = metrics_dict(test_y_true, test_y_pred, test_y_proba)

    # 4. Confusion matrices
    train_cm = confusion_matrix(train_y_true, train_y_pred)
    test_cm = confusion_matrix(test_y_true, test_y_pred)

    # 5. Save all numbers to a text file
    txt_path = os.path.join(run_dir, "metrics.txt")
    with open(txt_path, "w") as f:
        f.write("=== Epoch-level Training Log ===\n")
        f.write(f"{'Epoch':<8} {'Loss':<12} {'Train F1':<12} {'Val F1':<12}\n")
        f.write("-" * 44 + "\n")
        for i, (loss, tr_f1, val_f1) in enumerate(zip(epoch_losses, epoch_f1s, epoch_val_f1s)):
            f.write(f"{i+1:<8} {loss:<12.4f} {tr_f1:<12.4f} {val_f1:<12.4f}\n")
        f.write("\n")

        f.write("=== Training Set Metrics ===\n")
        for k, v in train_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("Confusion Matrix:\n")
        f.write(f"{train_cm}\n\n")

        f.write("=== Test Set Metrics ===\n")
        for k, v in test_metrics.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write("Confusion Matrix:\n")
        f.write(f"{test_cm}\n")
    print(f"Metrics saved to {txt_path}")

    # 6. Print to console (like old print_matrices)
    print("\n========== Train Metrics ==========")
    print(f"Accuracy:  {train_metrics['Accuracy']:.4f}")
    print(f"Precision: {train_metrics['Precision']:.4f}")
    print(f"Recall:    {train_metrics['Recall']:.4f}")
    print(f"F1:        {train_metrics['F1']:.4f}")
    print(f"ROC‑AUC:   {train_metrics['ROC-AUC']:.4f}")
    print(f"Avg Prec:  {train_metrics['Avg Precision']:.4f}")
    print(train_cm)

    print("\n========== Test Metrics ==========")
    print(f"Accuracy:  {test_metrics['Accuracy']:.4f}")
    print(f"Precision: {test_metrics['Precision']:.4f}")
    print(f"Recall:    {test_metrics['Recall']:.4f}")
    print(f"F1:        {test_metrics['F1']:.4f}")
    print(f"ROC‑AUC:   {test_metrics['ROC-AUC']:.4f}")
    print(f"Avg Prec:  {test_metrics['Avg Precision']:.4f}")
    print(test_cm)

    # 7. Save ROC & PR curves (for test set, optionally train)
    _plot_roc_curve(test_y_true, test_y_proba, run_dir, label="Test", show=show_plots)
    _plot_pr_curve(test_y_true, test_y_proba, run_dir, label="Test", show=show_plots)
    # Uncomment the following lines if you want train curves as well
    _plot_roc_curve(train_y_true, train_y_proba, run_dir, label="Train", show=show_plots)
    _plot_pr_curve(train_y_true, train_y_proba, run_dir, label="Train", show=show_plots)

    return run_id


def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_geometric.seed_everything(seed) 





def print_graph_summary(data):
    """Print a clean summary of node and edge types."""
    print("\nGraph construction completed.\n")

    # ----- Node types -----
    print(f"Node types ({len(data.node_types)}):")
    # Sort alphabetically so similar names group together
    for ntype in sorted(data.node_types):
        n_nodes = data[ntype].num_nodes
        print(f"  {ntype:25s} {n_nodes:>10,} nodes")
    print()

    # ----- Edge types -----
    print(f"Edge type triples: {len(data.edge_types)}")
    # Group by the relation name (the middle string) and sum edges
    rel_info = defaultdict(lambda: {"count": 0, "directions": 0})
    for src, rel, dst in data.edge_types:
        rel_info[rel]["directions"] += 1
        rel_info[rel]["count"] += data[src, rel, dst].edge_index.size(1)

    print(f"Unique relations: {len(rel_info)}")
    for rel, info in sorted(rel_info.items()):
        print(f"  {rel:40s} {info['count']:>10,} edges  ({info['directions']} directions)")
    print()
