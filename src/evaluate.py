"""Model evaluation, pixel-level confusion matrix, ROC/PR curves, and qualitative visualizations."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .train import compute_batch_confusion_counts, metrics_from_counts
from .utils import save_json


def _safe_div(num: float, den: float, empty_val: float = 1.0) -> float:
    return float(num / den) if den > 0 else float(empty_val)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.50,
    pixel_area_km2: float = 0.0009,
    use_amp: bool = True,
    save_predictions_dir: Optional[str | Path] = None,
    sensor_tag: str = "sentinel2_test",
) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, np.ndarray]]:
    """Run inference and compute global + per-patch metrics, ROC/PR arrays, and optional saved maps."""
    model.eval()
    g_tp = g_fp = g_fn = g_tn = 0
    bce_sum = 0.0
    valid_pixel_total = 0

    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    patch_rows: List[Dict[str, Any]] = []
    saved_samples: List[Dict[str, Any]] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for images, masks, valid, patch_ids in tqdm(loader, desc=f"Evaluating [{sensor_tag}]", leave=False):
        images_dev = images.to(device, non_blocking=True)
        masks_dev = masks.to(device, non_blocking=True)
        valid_dev = valid.to(device, non_blocking=True)

        with torch.amp.autocast(device.type, enabled=(use_amp and device.type == "cuda")):
            logits = model(images_dev)

        logits_f = logits.float()
        probs = torch.sigmoid(logits_f)

        bce_map = F.binary_cross_entropy_with_logits(logits_f, masks_dev, reduction="none")
        v_bool = valid_dev > 0.5
        bce_sum += float((bce_map * v_bool.float()).sum().item())
        valid_pixel_total += int(v_bool.sum().item())

        tp, fp, fn, tn = compute_batch_confusion_counts(probs, masks_dev, valid_dev, threshold)
        g_tp += tp
        g_fp += fp
        g_fn += fn
        g_tn += tn

        probs_np = probs.cpu().numpy()
        masks_np = masks.numpy()
        valid_np = valid.numpy()

        for b in range(images.size(0)):
            pid = patch_ids[b]
            vb = valid_np[b, 0] > 0.5
            pb = probs_np[b, 0]
            gb = masks_np[b, 0] >= 0.5
            pred_b = (pb >= threshold) & vb
            gt_b = gb & vb

            ptp = int((pred_b & gt_b).sum())
            pfp = int((pred_b & (~gt_b)).sum())
            pfn = int(((~pred_b) & gt_b).sum())
            ptn = int(((~pred_b) & (~gt_b)).sum())

            pdice = _safe_div(2 * ptp, 2 * ptp + pfp + pfn, empty_val=1.0)
            piou = _safe_div(ptp, ptp + pfp + pfn, empty_val=1.0)
            pprec = _safe_div(ptp, ptp + pfp, empty_val=1.0 if pfn == 0 else 0.0)
            prec = _safe_div(ptp, ptp + pfn, empty_val=1.0 if pfp == 0 else 0.0)
            pspec = _safe_div(ptn, ptn + pfp, empty_val=1.0)
            pacc = _safe_div(ptp + ptn, ptp + pfp + pfn + ptn, empty_val=1.0)

            gt_px = int(gt_b.sum())
            pred_px = int(pred_b.sum())
            patch_rows.append(
                {
                    "patch_id": pid,
                    "tp": ptp,
                    "fp": pfp,
                    "fn": pfn,
                    "tn": ptn,
                    "valid_pixels": int(vb.sum()),
                    "gt_glacier_pixels": gt_px,
                    "pred_glacier_pixels": pred_px,
                    "gt_area_km2": round(gt_px * pixel_area_km2, 6),
                    "pred_area_km2": round(pred_px * pixel_area_km2, 6),
                    "dice": pdice,
                    "iou": piou,
                    "precision": pprec,
                    "recall": prec,
                    "specificity": pspec,
                    "accuracy": pacc,
                }
            )
            all_probs.append(pb[vb].astype(np.float32))
            all_targets.append(gb[vb].astype(np.uint8))

            if len(saved_samples) < 12 or gt_px > 3000:
                if len(saved_samples) < 20:
                    saved_samples.append(
                        {
                            "patch_id": pid,
                            "prob": pb.astype(np.float32),
                            "pred": pred_b.astype(np.uint8),
                            "gt": gt_b.astype(np.uint8),
                            "valid": vb.astype(np.uint8),
                        }
                    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    inf_sec = time.perf_counter() - t0

    global_metrics = metrics_from_counts(g_tp, g_fp, g_fn, g_tn)
    global_metrics["bce_loss"] = float(bce_sum / max(1, valid_pixel_total))
    global_metrics["confusion_matrix"] = {"TP": g_tp, "FP": g_fp, "FN": g_fn, "TN": g_tn}
    global_metrics["num_patches"] = len(patch_rows)
    global_metrics["valid_pixels"] = valid_pixel_total
    global_metrics["total_inference_sec"] = round(inf_sec, 4)
    global_metrics["ms_per_patch"] = round((inf_sec * 1000.0) / max(1, len(patch_rows)), 3)

    flat_probs = np.concatenate(all_probs)
    flat_targets = np.concatenate(all_targets)

    # Compute exact ROC & PR curves (subsample uniformly if >2M pixels for plotting speed; keep exact AUC/AP)
    roc_auc = float(roc_auc_score(flat_targets, flat_probs))
    pr_ap = float(average_precision_score(flat_targets, flat_probs))
    global_metrics["roc_auc"] = roc_auc
    global_metrics["pr_average_precision"] = pr_ap

    if len(flat_probs) > 500_000:
        step = max(1, len(flat_probs) // 500_000)
        fpr, tpr, _ = roc_curve(flat_targets[::step], flat_probs[::step])
        prec_c, rec_c, _ = precision_recall_curve(flat_targets[::step], flat_probs[::step])
    else:
        fpr, tpr, _ = roc_curve(flat_targets, flat_probs)
        prec_c, rec_c, _ = precision_recall_curve(flat_targets, flat_probs)

    patch_df = pd.DataFrame(patch_rows)
    if save_predictions_dir is not None:
        pdir = Path(save_predictions_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        patch_df.to_csv(pdir / f"{sensor_tag}_patch_metrics.csv", index=False)
        save_json(global_metrics, pdir / f"{sensor_tag}_global_metrics.json")

    curves = {
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": np.array([roc_auc]),
        "pr_precision": prec_c,
        "pr_recall": rec_c,
        "pr_ap": np.array([pr_ap]),
    }
    return global_metrics, patch_df, curves


def plot_training_curves(history_df: pd.DataFrame, out_dir: str | Path) -> List[Path]:
    """Generate training/validation loss, Dice, IoU, and precision-recall progression plots."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Loss curves
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(history_df["epoch"], history_df["train_loss"], marker="o", lw=2, label="Train Loss")
    ax.plot(history_df["epoch"], history_df["val_loss"], marker="s", lw=2, label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("0.5 BCE + 0.5 Dice Loss")
    ax.set_title("Training and Validation Loss Curves")
    ax.legend()
    p1 = out_dir / "training_validation_loss.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    saved.append(p1)

    # 2. Dice curves
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(history_df["epoch"], history_df["train_dice"], marker="o", lw=2, label="Train Dice")
    ax.plot(history_df["epoch"], history_df["val_dice"], marker="s", lw=2, label="Validation Dice")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice Coefficient")
    ax.set_title("Training and Validation Dice Score Curves")
    ax.set_ylim(0, 1.0)
    ax.legend()
    p2 = out_dir / "training_validation_dice.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    saved.append(p2)

    # 3. IoU curves
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(history_df["epoch"], history_df["train_iou"], marker="o", lw=2, label="Train IoU")
    ax.plot(history_df["epoch"], history_df["val_iou"], marker="s", lw=2, label="Validation IoU")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Intersection over Union (IoU)")
    ax.set_title("Training and Validation IoU Curves")
    ax.set_ylim(0, 1.0)
    ax.legend()
    p3 = out_dir / "training_validation_iou.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    saved.append(p3)

    return saved


def plot_evaluation_figures(
    global_metrics: Dict[str, Any],
    curves: Dict[str, np.ndarray],
    out_dir: str | Path,
    prefix: str = "test",
) -> List[Path]:
    """Generate precision/recall bar chart, confusion matrix heatmap, ROC curve, and PR curve."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Precision, Recall, Dice, IoU, Specificity comparison
    names = ["Dice / F1", "IoU", "Precision", "Recall", "Specificity", "Accuracy"]
    vals = [
        global_metrics["dice"],
        global_metrics["iou"],
        global_metrics["precision"],
        global_metrics["recall"],
        global_metrics["specificity"],
        global_metrics["accuracy"],
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(names, vals, color=["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#17becf"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Independent 2024 Test Evaluation Metrics (Precision vs Recall & Overlap)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", va="bottom", fontsize=9.5)
    p1 = out_dir / f"{prefix}_precision_recall_metrics.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    saved.append(p1)

    # 2. Confusion Matrix Heatmap
    cm = global_metrics["confusion_matrix"]
    mat = np.array([[cm["TP"], cm["FN"]], [cm["FP"], cm["TN"]]], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        mat,
        annot=True,
        fmt=",",
        cmap="Blues",
        xticklabels=["Predicted Glacier", "Predicted Background"],
        yticklabels=["Actual Glacier", "Actual Background"],
        ax=ax,
    )
    ax.set_title("Pixel-Level Confusion Matrix (2024 Sentinel-2 Test Set)")
    p2 = out_dir / f"{prefix}_confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    saved.append(p2)

    # 3. ROC Curve
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    roc_auc = float(curves["roc_auc"][0])
    ax.plot(curves["fpr"], curves["tpr"], lw=2, color="#1f77b4", label=f"Attention U-Net + CBAM (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    p3 = out_dir / f"{prefix}_roc_curve.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    saved.append(p3)

    # 4. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    pr_ap = float(curves["pr_ap"][0])
    ax.plot(curves["pr_recall"], curves["pr_precision"], lw=2, color="#d62728", label=f"AP = {pr_ap:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curve (2024 Test Set)")
    ax.legend(loc="lower left")
    p4 = out_dir / f"{prefix}_pr_curve.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    saved.append(p4)

    return saved


def _stretch_rgb(arr: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    """Percentile stretch [3, H, W] -> [H, W, 3] in [0, 1]."""
    img = np.moveaxis(arr, 0, -1).astype(np.float32)
    out = np.zeros_like(img)
    for c in range(3):
        ch = img[:, :, c]
        lo, hi = np.percentile(ch, [p_low, p_high])
        if hi > lo:
            out[:, :, c] = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
    return out


def plot_qualitative_patch_panels(
    model: nn.Module,
    patch_files: List[Path],
    device: torch.device,
    out_dir: str | Path,
    threshold: float = 0.50,
    num_examples: int = 4,
) -> List[Path]:
    """Plot RGB, False-Color, RGI Mask, Predicted Mask, Prob Map, Boundary Overlay, Spatial Error Map."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    saved: List[Path] = []

    # Rank patches by glacier pixel count so we showcase informative glacier boundary patches
    ranked: List[Tuple[int, Path]] = []
    for fp in patch_files:
        with np.load(fp) as d:
            gp = int((d["mask"][0] > 0).sum())
            if gp > 1500:
                ranked.append((gp, fp))
    ranked.sort(key=lambda x: x[0], reverse=True)
    if not ranked:
        ranked = [(0, fp) for fp in patch_files[:num_examples]]

    # Pick diverse glacier-rich patches across top quartiles
    step = max(1, len(ranked) // num_examples)
    chosen = [ranked[i * step][1] for i in range(min(num_examples, len(ranked)))]

    for idx, fp in enumerate(chosen):
        with np.load(fp) as d:
            norm_img = d["image"].astype(np.float32)
            raw_img = d["raw_image"].astype(np.float32)
            gt = d["mask"][0].astype(np.uint8)
            valid = d["valid_mask"][0].astype(np.uint8)

        with torch.no_grad():
            inp = torch.from_numpy(norm_img).unsqueeze(0).to(device)
            prob = torch.sigmoid(model(inp)).squeeze().cpu().numpy()

        pred = ((prob >= threshold) & (valid > 0)).astype(np.uint8)
        gt_v = (gt & (valid > 0)).astype(np.uint8)

        rgb = _stretch_rgb(raw_img[[2, 1, 0]])        # B04, B03, B02
        fcc = _stretch_rgb(raw_img[[3, 2, 1]])        # NIR, Red, Green

        # Spatial error map: 0=TN (black), 1=TP (green), 2=FP (orange), 3=FN (red)
        err_rgb = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.float32)
        err_rgb[(pred == 1) & (gt_v == 1)] = [0.18, 0.80, 0.44]  # TP: Green
        err_rgb[(pred == 1) & (gt_v == 0)] = [0.95, 0.61, 0.07]  # FP: Orange
        err_rgb[(pred == 0) & (gt_v == 1)] = [0.91, 0.30, 0.24]  # FN: Red

        fig, axes = plt.subplots(1, 7, figsize=(24.5, 3.8))
        axes[0].imshow(rgb)
        axes[0].set_title("True Color RGB")
        axes[1].imshow(fcc)
        axes[1].set_title("False Color (NIR-R-G)")
        axes[2].imshow(gt_v, cmap="Blues", vmin=0, vmax=1)
        axes[2].set_title("RGI 6.0 Reference")
        axes[3].imshow(pred, cmap="Greens", vmin=0, vmax=1)
        axes[3].set_title("Predicted Mask")
        im_p = axes[4].imshow(prob, cmap="magma", vmin=0, vmax=1)
        axes[4].set_title("Probability Map")
        plt.colorbar(im_p, ax=axes[4], fraction=0.046, pad=0.04)

        axes[5].imshow(fcc)
        axes[5].contour(gt_v, levels=[0.5], colors=["cyan"], linewidths=1.2)
        axes[5].contour(pred, levels=[0.5], colors=["yellow"], linewidths=1.2)
        axes[5].set_title("Boundary Overlay\n(Cyan=RGI, Yellow=Pred)")

        axes[6].imshow(err_rgb)
        axes[6].set_title("Spatial Error Map\n(G=TP, O=FP, R=FN)")

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(f"Qualitative Segmentation Analysis — {fp.stem}", fontsize=13, y=1.02)
        fig.tight_layout()
        out_fp = out_dir / f"qualitative_panel_{idx + 1}_{fp.stem}.png"
        fig.savefig(out_fp, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_fp)

    return saved
