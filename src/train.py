import gc
import os
import json

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import f1_score, roc_auc_score
from tqdm.auto import tqdm

from config import configs, update_configs_from_args, parse_train_args, MODEL_KEYS, CHECKPOINT_NAMES
from data_pipeline import prepare_data, build_loaders, get_model, predict_runs
from utils import (
    seed_everything, make_run_id, print_banner, plot_training_curves,
    save_training_log, save_json, find_best_threshold,
)


# checkpoint name -> (history metric, direction)
CHECKPOINT_CRITERIA = {
    "best_train_loss": ("train_loss", "min"),
    "best_val_loss":   ("val_loss",   "min"),
    "best_val_auc":    ("val_auc",    "max"),
    "best_val_f1":     ("val_f1",     "max"),
}


def _is_better(new, old, direction):
    return new < old if direction == "min" else new > old


def train(model, optimizer, scheduler, loss_fn, train_loader, val_loader, num_epochs, device, threshold,
          model_dir, output_dir, clip_grad=1.0, val_runs=1, scheduler_metric="val_loss", show_plots=True):
    """
    Training phase only. Keeps 4 best checkpoints (train loss, val loss, val AUC, val F1) which are written to
    model_dir the moment they improve. Returns history and the checkpoint book-keeping dict.
    """
    history = {k: [] for k in ["train_loss", "val_loss", "train_f1", "val_f1", "val_auc", "lr"]}

    best = {
        name: {"metric": metric, "direction": direction,
               "value": float("inf") if direction == "min" else float("-inf"), "epoch": None}
        for name, (metric, direction) in CHECKPOINT_CRITERIA.items()
    }

    epoch_pbar = tqdm(range(num_epochs), desc="Training Epochs", unit="epoch")

    for epoch in epoch_pbar:
        # ------------------------------ training pass ------------------------------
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

        train_loss = total_loss / len(train_loader)
        y_true_train = torch.cat(all_train_labels).numpy()
        y_pred_train = torch.cat(all_train_preds).numpy()
        train_f1 = f1_score(y_true_train, y_pred_train, zero_division=0)

        # ------------------------------ validation (val_runs passes, averaged) ------------------------------
        val_labels, val_probs_runs, val_loss_runs = predict_runs(model, val_loader, device, runs=val_runs, loss_fn=loss_fn)
        val_f1 = float(np.mean([f1_score(val_labels, (p > threshold).astype(int), zero_division=0) for p in val_probs_runs]))
        val_auc = float(np.mean([roc_auc_score(val_labels, p) for p in val_probs_runs]))
        val_loss = float(np.mean(val_loss_runs))

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_f1"].append(train_f1)
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_auc)
        history["lr"].append(current_lr)

        print(f"epoch {epoch+1} - loss={train_loss:.4f} | val_loss={val_loss:.4f} | train_f1={train_f1:.4f} | "
              f"val_f1={val_f1:.4f} | val_auc={val_auc:.4f} | lr={current_lr:.2e}")

        epoch_pbar.set_postfix(
            loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            val_f1=f"{val_f1:.4f}",
            val_auc=f"{val_auc:.4f}",
            lr=f"{current_lr:.1e}"
        )

        # ------------------------------ checkpoints (each criterion independent) ------------------------------
        for name, info in best.items():
            value = history[info["metric"]][-1]
            if _is_better(value, info["value"], info["direction"]):
                info["value"] = value
                info["epoch"] = epoch + 1
                torch.save(model.state_dict(), os.path.join(model_dir, f"{name}.pth"))
                print(f"  ✓ New {name}: {info['metric']}={value:.4f} — checkpoint saved")

        # ------------------------------ LR scheduler ------------------------------
        if scheduler is not None:
            scheduler.step(history[scheduler_metric][-1])
            new_lr = optimizer.param_groups[0]["lr"]
            if new_lr < current_lr:
                print(f"  ↓ LR reduced: {current_lr:.2e} -> {new_lr:.2e} (monitoring {scheduler_metric})")

    plot_training_curves(history, output_dir, show=show_plots)
    save_training_log(history, output_dir)

    return history, best


def calibrate_checkpoints(model, best, val_loader, device, val_runs, model_dir, calibrate, fixed_threshold):
    """
    For every saved checkpoint: load it, collect (averaged) validation probabilities and find the threshold that
    maximises validation F1. Threshold never influences training - this is a post-training step only.
    """
    results = {}
    for name, info in best.items():
        ckpt_path = os.path.join(model_dir, f"{name}.pth")
        if info["epoch"] is None or not os.path.exists(ckpt_path):
            print(f"[{name}] no checkpoint was saved, skipping")
            continue

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        labels, probs_runs, _ = predict_runs(model, val_loader, device, runs=val_runs)
        probs = np.mean(probs_runs, axis=0)

        if calibrate:
            thr, val_f1 = find_best_threshold(labels, probs)
        else:
            thr = fixed_threshold
            val_f1 = f1_score(labels, (probs > thr).astype(int), zero_division=0)

        results[name] = {
            "threshold": thr,
            "val_f1_at_threshold": float(val_f1),
            "val_auc": float(roc_auc_score(labels, probs)),
            "epoch": info["epoch"],
            "criterion": info["metric"],
            "criterion_value": float(info["value"]),
            "calibrated": bool(calibrate),
        }
    return results


if __name__ == "__main__":

    # target_node_type => TransactionID

    seed_everything(42)

    args = parse_train_args()
    configs = update_configs_from_args(configs, args)

    data, labels, train_mask, val_mask, test_mask = prepare_data(configs)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, schedule = build_loaders(data, train_mask, val_mask, test_mask, configs)
    del test_loader    # test set is only used in test.py
    gc.collect()

    model = get_model(data, configs, device)
    print(f"\n\nModdel initialized:\n {model}\n")

    # Auto-compute pos_weight from training label distribution
    # Disable with: python src/train.py --disable_pos_weight
    pos_weight_value = None
    train_labels_np = labels[train_mask].numpy()
    n_neg = int((train_labels_np == 0).sum())
    n_pos = int((train_labels_np == 1).sum())
    if configs["use_pos_weight"]:
        pos_weight_value = n_neg / n_pos
        pw = torch.tensor([pos_weight_value], dtype=torch.float32).to(device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        loss_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=configs["lr"], weight_decay=configs["weight_decay"])

    scheduler = None
    if configs["use_lr_scheduler"]:
        mode = "min" if configs["scheduler_metric"].endswith("loss") else "max"
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=configs["lr_factor"],
            patience=configs["lr_patience"], min_lr=configs["lr_min"]
        )

    # ---------------- run folders ----------------
    run_id = make_run_id()
    model_dir = os.path.join(configs["model_dir"], run_id)
    output_dir = os.path.join(configs["output_dir"], run_id)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # save everything test.py needs to rebuild this exact model
    save_json({
        "run_id": run_id,
        "configs": {k: configs[k] for k in MODEL_KEYS},
        "all_configs": configs,
        "in_channels": int(data["Target"].x.shape[1]),
        "pos_weight": pos_weight_value,
    }, os.path.join(model_dir, "run_config.json"))

    # ---------------- pre-training banner ----------------
    n_params = sum(p.numel() for p in model.parameters())
    print_banner("TRAINING CONFIGURATION", {
        "Run": {
            "run_id": run_id,
            "model dir": model_dir,
            "output dir": output_dir,
            "device": device,
        },
        "Optimization": {
            "optimizer": "Adam",
            "learning rate": configs["lr"],
            "weight decay": configs["weight_decay"],
            "epochs": configs["num_epochs"],
            "batch size": configs["batch_size"],
            "gradient clipping": configs["clip_grad"] if configs["clip_grad"] > 0 else "disabled",
            "loss": "BCEWithLogitsLoss" + (f" (pos_weight={pos_weight_value:.2f})" if pos_weight_value else " (unweighted)"),
        },
        "LR scheduler": {
            "enabled": configs["use_lr_scheduler"],
            "type": "ReduceLROnPlateau" if configs["use_lr_scheduler"] else "-",
            "monitored metric": configs["scheduler_metric"] if configs["use_lr_scheduler"] else "-",
            "mode": ("min" if configs["scheduler_metric"].endswith("loss") else "max") if configs["use_lr_scheduler"] else "-",
            "factor / patience / min_lr": f"{configs['lr_factor']} / {configs['lr_patience']} / {configs['lr_min']}" if configs["use_lr_scheduler"] else "-",
        },
        "Model": {
            "gnn layers": configs["num_layers"],
            "embedding dim": configs["embedding_dim"],
            "hidden channels": configs["hidden_channels"],
            "dropout": configs["dropout"],
            "normalization": configs["use_norm"],
            "relation aggregation": configs["hetero_aggr"],
            "root weight (SAGEConv)": configs["root_weight"],
            "trainable parameters": f"{n_params:,}",
        },
        "Sampling": {
            "neighbors per layer": schedule,
        },
        "Data": {
            "train nodes": f"{int(train_mask.sum()):,}  (fraud: {n_pos:,}, non-fraud: {n_neg:,})",
            "val nodes": f"{int(val_mask.sum()):,}  (fraud rate {labels[val_mask].mean().item():.4%})",
            "train fraud rate": f"{labels[train_mask].mean().item():.4%}",
            "val passes per epoch": configs["val_runs"],
            "fixed threshold (per-epoch F1)": configs["threshold"],
        },
        "Checkpoints": {
            "criteria": ", ".join(CHECKPOINT_NAMES),
            "threshold calibration after training": configs["calibrate_threshold"],
        },
    })

    print("Starting Training.....")

    history, best = train(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=configs["num_epochs"],
        device=device,
        threshold=configs["threshold"],
        model_dir=model_dir,
        output_dir=output_dir,
        clip_grad=configs["clip_grad"],
        val_runs=configs["val_runs"],
        scheduler_metric=configs["scheduler_metric"],
        show_plots=True
    )

    # ---------------- threshold calibration for each best model ----------------
    print("\nCalibrating thresholds on validation set for every checkpoint...")
    results = calibrate_checkpoints(
        model, best, val_loader, device, configs["val_runs"], model_dir,
        configs["calibrate_threshold"], configs["threshold"]
    )
    save_json(results, os.path.join(model_dir, "thresholds.json"))

    # ---------------- final summary ----------------
    print("\n" + "=" * 100)
    print("TRAINING FINISHED")
    print("=" * 100)
    print(f"{'Checkpoint':<18}{'Epoch':<8}{'Criterion':<14}{'Value':<10}{'Best threshold':<16}{'Val F1@thr':<12}{'Val AUC':<10}")
    for name, r in results.items():
        print(f"{name:<18}{r['epoch']:<8}{r['criterion']:<14}{r['criterion_value']:<10.4f}"
              f"{r['threshold']:<16.2f}{r['val_f1_at_threshold']:<12.4f}{r['val_auc']:<10.4f}")
    print(f"\nRun id        : {run_id}")
    print(f"Checkpoints   : {model_dir}")
    print(f"Training logs : {output_dir}")
    print(f"\nTo test all 4 models (using calibrated thresholds):")
    print(f"    python src/test.py --run_id {run_id}")
    print(f"To test one model with your own threshold:")
    print(f"    python src/test.py --run_id {run_id} --checkpoints best_val_auc --test_threshold 0.3\n")
