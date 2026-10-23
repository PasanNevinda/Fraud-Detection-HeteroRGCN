import os

import numpy as np
import torch

from config import configs, MODEL_KEYS, CHECKPOINT_NAMES, parse_test_args
from data_pipeline import prepare_data, build_loaders, get_model, predict_runs
from utils import seed_everything, load_json, save_eval_report, print_banner


def _resolve_checkpoints(arg):
    if arg.strip().lower() == "all":
        return list(CHECKPOINT_NAMES)
    names = [n.strip() for n in arg.split(",") if n.strip()]
    for n in names:
        if n not in CHECKPOINT_NAMES:
            raise ValueError(f"Unknown checkpoint '{n}'. Choose from: {CHECKPOINT_NAMES}")
    return names


if __name__ == "__main__":

    seed_everything(42)

    args = parse_test_args()

    model_dir = os.path.join(args.model_dir, args.run_id)
    output_dir = os.path.join(args.output_dir, args.run_id)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Run folder not found: {model_dir}")

    # rebuild the exact configuration used for training
    run_cfg = load_json(os.path.join(model_dir, "run_config.json"))
    for k in MODEL_KEYS:
        configs[k] = run_cfg["configs"][k]

    thresholds = {}
    thr_path = os.path.join(model_dir, "thresholds.json")
    if os.path.exists(thr_path):
        thresholds = load_json(thr_path)

    checkpoints = _resolve_checkpoints(args.checkpoints)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data, labels, train_mask, val_mask, test_mask = prepare_data(configs)
    _, _, test_loader, schedule = build_loaders(data, train_mask, val_mask, test_mask, configs)

    model = get_model(data, configs, device)

    print_banner("TEST CONFIGURATION", {
        "Run": {"run_id": args.run_id, "device": device},
        "Model": {k: configs[k] for k in MODEL_KEYS if k not in ("batch_size", "base_val", "factor", "val_ratio")},
        "Test": {
            "test nodes": f"{int(test_mask.sum()):,}  (fraud rate {labels[test_mask].mean().item():.4%})",
            "checkpoints": ", ".join(checkpoints),
            "threshold mode": args.test_threshold,
            "test passes (averaged)": args.test_runs,
            "neighbors per layer": schedule,
        },
    })

    summary = []
    for name in checkpoints:
        ckpt_path = os.path.join(model_dir, f"{name}.pth")
        if not os.path.exists(ckpt_path):
            print(f"[{name}] checkpoint file not found, skipping")
            continue

        # ---- threshold selection ----
        if args.test_threshold.lower() == "calibrated":
            if name in thresholds:
                thr = thresholds[name]["threshold"]
                thr_src = "calibrated on val"
            else:
                thr, thr_src = 0.5, "default (no calibrated value saved)"
        else:
            thr, thr_src = float(args.test_threshold), "manual"

        print(f"\n########## Testing {name}  |  threshold={thr:.4f} ({thr_src}) ##########")

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        y_true, probs_runs, _ = predict_runs(model, test_loader, device, runs=args.test_runs)
        y_proba = np.mean(probs_runs, axis=0)

        info = {"checkpoint": name, "run_id": args.run_id, "threshold source": thr_src, "test passes": args.test_runs}
        if name in thresholds:
            info["checkpoint epoch"] = thresholds[name]["epoch"]

        metrics = save_eval_report(
            os.path.join(output_dir, f"test_{name}"), f"Test set - {name}",
            y_true, y_proba, thr, show_plots=False, extra_info=info
        )
        summary.append((name, thr, metrics))

    # ---- comparison table ----
    if summary:
        header = f"{'Checkpoint':<18}{'Thr':<7}{'Acc':<9}{'Prec':<9}{'Recall':<9}{'F1':<9}{'ROC-AUC':<10}{'AvgPrec':<9}"
        lines = [header, "-" * len(header)]
        for name, thr, m in summary:
            lines.append(
                f"{name:<18}{thr:<7.2f}{m['Accuracy']:<9.4f}{m['Precision']:<9.4f}{m['Recall']:<9.4f}"
                f"{m['F1']:<9.4f}{m['ROC-AUC']:<10.4f}{m['Avg Precision']:<9.4f}"
            )
        table = "\n".join(lines)
        print("\n" + "=" * len(header) + "\nTEST SUMMARY\n" + "=" * len(header))
        print(table)

        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "test_summary.txt"), "w") as f:
            f.write(table + "\n")
        print(f"\nSummary saved to {os.path.join(output_dir, 'test_summary.txt')}")
