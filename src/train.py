"""Training loop with AMP, masked hybrid BCE+Dice loss, cosine annealing, and resume support."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .utils import save_json


class MaskedHybridBCEDiceLoss(nn.Module):
    """0.5 * Masked BCEWithLogitsLoss + 0.5 * Masked Soft Dice Loss."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        valid = valid_mask > 0.5
        bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        valid_count = valid.sum().clamp_min(1)
        bce_loss = (bce_map * valid.float()).sum() / valid_count

        probs = torch.sigmoid(logits) * valid.float()
        t_masked = targets * valid.float()
        intersection = (probs * t_masked).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + t_masked.sum(dim=(1, 2, 3))
        dice_per_sample = (2.0 * intersection + self.eps) / (denom + self.eps)
        dice_loss = 1.0 - dice_per_sample.mean()

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def compute_batch_confusion_counts(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    threshold: float = 0.50,
) -> Tuple[int, int, int, int]:
    """Accumulate pixel-level TP, FP, FN, TN over valid pixels only."""
    valid = valid_mask > 0.5
    preds = (probs >= threshold) & valid
    gt = (targets >= 0.5) & valid

    tp = int((preds & gt).sum().item())
    fp = int((preds & (~gt)).sum().item())
    fn = int(((~preds) & gt).sum().item())
    tn = int(((~preds) & (~gt)).sum().item())
    return tp, fp, fn, tn


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int, eps: float = 1e-8) -> Dict[str, float]:
    """Compute segmentation metrics from global pixel confusion counts."""
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    specificity = tn / (tn + fp + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(dice),
        "specificity": float(specificity),
        "accuracy": float(accuracy),
    }


def run_smoke_test(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Dict[str, Any]:
    """Run a 2-batch forward/backward smoke test to verify shapes, AMP, and loss."""
    model.train()
    criterion = MaskedHybridBCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    losses: List[float] = []
    for step, (images, masks, valid, _) in enumerate(train_loader):
        if step >= 2:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=(use_amp and device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, masks, valid)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.item()))

    return {
        "smoke_test_passed": True,
        "batches_tested": len(losses),
        "batch_losses": losses,
        "device": str(device),
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Dict[str, Any],
    checkpoint_dir: str | Path,
    model_dir: str | Path,
    log_dir: str | Path,
    device: torch.device,
    resume: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Train model with AMP, cosine annealing, early stopping, and resume checkpointing."""
    tcfg = cfg["training"]
    max_epochs = int(tcfg["max_epochs"])
    patience = int(tcfg["early_stopping_patience"])
    threshold = float(tcfg["prediction_threshold"])
    use_amp = bool(tcfg["mixed_precision"]) and (device.type == "cuda")

    checkpoint_dir = Path(checkpoint_dir)
    model_dir = Path(model_dir)
    log_dir = Path(log_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt_path = checkpoint_dir / "last_checkpoint.pth"
    best_model_path = model_dir / "best_attention_unet_cbam.pth"

    criterion = MaskedHybridBCEDiceLoss(
        bce_weight=float(tcfg["loss_bce_weight"]),
        dice_weight=float(tcfg["loss_dice_weight"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    accumulated_train_sec = 0.0

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_dice = float(ckpt["best_val_dice"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        history = list(ckpt.get("history", []))
        accumulated_train_sec = float(ckpt.get("accumulated_train_sec", 0.0))

    run_start = time.perf_counter()

    for epoch in range(start_epoch, max_epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        tr_tp = tr_fp = tr_fn = tr_tn = 0

        for images, masks, valid, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs} [Train]", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, masks, valid)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += float(loss.item()) * images.size(0)
            with torch.no_grad():
                probs = torch.sigmoid(logits.float())
                tp, fp, fn, tn = compute_batch_confusion_counts(probs, masks, valid, threshold)
                tr_tp += tp
                tr_fp += fp
                tr_fn += fn
                tr_tn += tn

        scheduler.step()
        tr_metrics = metrics_from_counts(tr_tp, tr_fp, tr_fn, tr_tn)
        train_loss = train_loss_sum / len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss_sum = 0.0
        va_tp = va_fp = va_fn = va_tn = 0
        with torch.no_grad():
            for images, masks, valid, _ in tqdm(val_loader, desc=f"Epoch {epoch}/{max_epochs} [Val]", leave=False):
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                valid = valid.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, masks, valid)
                val_loss_sum += float(loss.item()) * images.size(0)
                probs = torch.sigmoid(logits.float())
                tp, fp, fn, tn = compute_batch_confusion_counts(probs, masks, valid, threshold)
                va_tp += tp
                va_fp += fp
                va_fn += fn
                va_tn += tn

        va_metrics = metrics_from_counts(va_tp, va_fp, va_fn, va_tn)
        val_loss = val_loss_sum / len(val_loader.dataset)
        ep_sec = time.perf_counter() - ep_start
        lr_now = float(optimizer.param_groups[0]["lr"])

        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": round(train_loss, 6),
            "train_dice": round(tr_metrics["dice"], 6),
            "train_iou": round(tr_metrics["iou"], 6),
            "val_loss": round(val_loss, 6),
            "val_dice": round(va_metrics["dice"], 6),
            "val_iou": round(va_metrics["iou"], 6),
            "val_precision": round(va_metrics["precision"], 6),
            "val_recall": round(va_metrics["recall"], 6),
            "epoch_time_sec": round(ep_sec, 2),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{max_epochs} | "
            f"Train Loss: {train_loss:.4f}, Dice: {tr_metrics['dice']:.4f}, IoU: {tr_metrics['iou']:.4f} | "
            f"Val Loss: {val_loss:.4f}, Dice: {va_metrics['dice']:.4f}, IoU: {va_metrics['iou']:.4f} | "
            f"Time: {ep_sec:.1f}s"
        )

        if va_metrics["dice"] > best_val_dice:
            best_val_dice = va_metrics["dice"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_dice": best_val_dice,
                    "val_iou": va_metrics["iou"],
                    "config": cfg,
                },
                best_model_path,
            )
        else:
            epochs_no_improve += 1

        total_elapsed = accumulated_train_sec + (time.perf_counter() - run_start)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_dice": best_val_dice,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
                "history": history,
                "accumulated_train_sec": total_elapsed,
            },
            last_ckpt_path,
        )

        pd.DataFrame(history).to_csv(log_dir / "training_history.csv", index=False)

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={patience}). Best epoch={best_epoch}.")
            break

    total_training_sec = accumulated_train_sec + (time.perf_counter() - run_start)
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(log_dir / "training_history.csv", index=False)

    summary = {
        "best_epoch": int(best_epoch),
        "best_val_dice": float(best_val_dice),
        "best_val_iou": float(hist_df.loc[hist_df["epoch"] == best_epoch, "val_iou"].iloc[0]) if best_epoch > 0 else 0.0,
        "epochs_completed": int(len(hist_df)),
        "total_training_time_sec": round(total_training_sec, 2),
        "total_training_time_min": round(total_training_sec / 60.0, 3),
        "best_model_path": str(best_model_path),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
    }
    save_json(summary, log_dir / "training_summary.json")
    return hist_df, summary
