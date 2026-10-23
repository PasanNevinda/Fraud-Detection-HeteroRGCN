import os
import json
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


def make_run_id():
    """Timestamp based id shared by model/<run_id> and output/<run_id>."""
    return datetime.now().strftime("%Y_%m_%d_%H_%M_%S")


# ----------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------
def plot_training_curves(history, run_dir, show=True):
    """Plot and save loss / F1 / AUC+LR curves for the whole training run."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5))

    ax1.plot(history["train_loss"], marker='o', color='red', label='Train loss')
    ax1.plot(history["val_loss"], marker='s', color='purple', label='Val loss')
    ax1.set_title('Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history["train_f1"], marker='o', color='blue', label='Train F1')
    ax2.plot(history["val_f1"], marker='s', color='orange', label='Val F1')
    ax2.set_title('F1 Score (fixed threshold)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('F1')
    ax2.legend()
    ax2.grid(True)

    ax3.plot(history["val_auc"], marker='o', color='green', label='Val ROC-AUC')
    ax3.set_title('Val ROC-AUC and Learning rate')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('ROC-AUC')
    ax3.grid(True)
    ax3b = ax3.twinx()
    ax3b.plot(history["lr"], color='gray', linestyle='--', label='LR')
    ax3b.set_ylabel('Learning rate')
    ax3b.set_yscale('log')
    lines = ax3.get_lines() + ax3b.get_lines()
    ax3.legend(lines, [l.get_label() for l in lines], loc="lower right")

    plt.tight_layout()
    path = os.path.join(run_dir, "training_curves.png")
    plt.savefig(path, dpi=120)

    if show:
        plt.show()
    else:
        plt.close()
    print(f"Training curves saved to {path}")


def _plot_roc_curve(y_true, y_proba, run_dir, label="Test", show=True):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.4f})')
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
    """Plot and save Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color='darkorange', lw=2,
             label=f'PR curve (AP = {ap:.4f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve ({label})')
    plt.legend(loc="lower right")
    plt.grid(True)

    path = os.path.join(run_dir, f"pr_curve_{label.lower()}.png")
    plt.savefig(path, dpi=120)
    if show:
        plt.show()
    else:
        plt.close()
    print(f"PR curve saved to {path}")


# ----------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_proba):
    """All scalar metrics + confusion matrix for one set of predictions."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
        "Avg Precision": average_precision_score(y_true, y_proba),
        "Confusion Matrix": confusion_matrix(y_true, y_pred),
    }


def find_best_threshold(y_true, y_proba, low=0.05, high=0.95, step=0.01):
    """
    Threshold calibration: sweep thresholds and return the one with the highest F1.
    This only affects binary predictions (F1, precision, recall, confusion matrix);
    loss, ROC-AUC and PR-AUC never depend on the threshold.
    Returns (best_threshold, best_f1).
    """
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(low, high + 1e-9, step):
        preds = (y_proba > t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 4), best_f1


def save_eval_report(report_dir, label, y_true, y_proba, threshold, show_plots=False, extra_info=None):
    """
    Evaluate probabilities at `threshold`, print the result, write metrics.txt and ROC / PR plots
    into report_dir. Returns the metrics dict.
    """
    os.makedirs(report_dir, exist_ok=True)
    y_pred = (y_proba > threshold).astype(int)
    metrics = compute_metrics(y_true, y_pred, y_proba)

    txt_path = os.path.join(report_dir, "metrics.txt")
    with open(txt_path, "w") as f:
        f.write(f"=== {label} ===\n")
        if extra_info:
            for k, v in extra_info.items():
                f.write(f"{k}: {v}\n")
        f.write(f"Threshold: {threshold:.4f}\n")
        for k, v in metrics.items():
            if k == "Confusion Matrix":
                continue
            f.write(f"{k}: {v:.4f}\n")
        f.write("Confusion Matrix:\n")
        f.write(f"{metrics['Confusion Matrix']}\n")
    print(f"Metrics saved to {txt_path}")

    print(f"\n========== {label} (threshold={threshold:.4f}) ==========")
    for k, v in metrics.items():
        if k == "Confusion Matrix":
            continue
        print(f"{k:<14}: {v:.4f}")
    print(metrics["Confusion Matrix"])

    _plot_roc_curve(y_true, y_proba, report_dir, label="Test", show=show_plots)
    _plot_pr_curve(y_true, y_proba, report_dir, label="Test", show=show_plots)

    return metrics


def save_training_log(history, run_dir):
    """Write the epoch level log table to train_log.txt."""
    path = os.path.join(run_dir, "train_log.txt")
    with open(path, "w") as f:
        f.write(f"{'Epoch':<7}{'TrainLoss':<11}{'ValLoss':<11}{'TrainF1':<10}{'ValF1':<10}{'ValAUC':<10}{'LR':<12}\n")
        f.write("-" * 71 + "\n")
        n = len(history["train_loss"])
        for i in range(n):
            f.write(
                f"{i+1:<7}{history['train_loss'][i]:<11.4f}{history['val_loss'][i]:<11.4f}"
                f"{history['train_f1'][i]:<10.4f}{history['val_f1'][i]:<10.4f}"
                f"{history['val_auc'][i]:<10.4f}{history['lr'][i]:<12.2e}\n"
            )
    print(f"Training log saved to {path}")


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


# ----------------------------------------------------------------------------------------
# Misc
# ----------------------------------------------------------------------------------------
def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_geometric.seed_everything(seed) 


def print_banner(title, sections):
    """Print a nicely formatted block. sections = {section_name: {key: value}}"""
    line = "=" * 70
    print(f"\n{line}\n{title}\n{line}")
    for name, items in sections.items():
        print(f"[{name}]")
        for k, v in items.items():
            print(f"  {k:<28}: {v}")
    print(f"{line}\n")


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
