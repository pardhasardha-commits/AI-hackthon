"""
Train and fine-tune a lightweight semantic segmentation model on the
Offroad Segmentation dataset.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / ".torch_cache"))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import lraspp_mobilenet_v3_large
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm

plt.switch_backend("Agg")

VALUE_MAP = {
    0: 0,
    100: 1,
    200: 2,
    300: 3,
    500: 4,
    550: 5,
    700: 6,
    800: 7,
    7100: 8,
    10000: 9,
}
NUM_CLASSES = len(VALUE_MAP)
IGNORE_INDEX = 255


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def convert_mask(mask: Image.Image) -> Image.Image:
    arr = np.array(mask, dtype=np.uint16)
    converted = np.zeros(arr.shape, dtype=np.uint8)
    for raw_value, class_id in VALUE_MAP.items():
        converted[arr == raw_value] = class_id
    return Image.fromarray(converted, mode="L")


class SegmentationDataset(Dataset):
    def __init__(self, root_dir: Path, image_size=(320, 576), augment=False):
        self.image_dir = root_dir / "Color_Images"
        self.mask_dir = root_dir / "Segmentation"
        self.image_size = image_size
        self.augment = augment
        self.ids = sorted([p.name for p in self.image_dir.glob("*.png")])
        if not self.ids:
            raise FileNotFoundError(f"No PNG images found in {self.image_dir}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        image_id = self.ids[idx]
        image = Image.open(self.image_dir / image_id).convert("RGB")
        mask = convert_mask(Image.open(self.mask_dir / image_id))

        if self.augment and random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        if self.augment and random.random() < 0.2:
            angle = random.uniform(-8.0, 8.0)
            image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)

        image = TF.resize(image, self.image_size, interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, self.image_size, interpolation=InterpolationMode.NEAREST)

        image = TF.to_tensor(image)
        image = TF.normalize(
            image,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        mask = torch.as_tensor(np.array(mask, dtype=np.int64))

        return image, mask, image_id


def create_model(num_classes: int) -> nn.Module:
    try:
        from torchvision.models import MobileNet_V3_Large_Weights

        model = lraspp_mobilenet_v3_large(
            weights=None,
            weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V2,
            num_classes=num_classes,
        )
        print("Loaded LR-ASPP with ImageNet-pretrained MobileNetV3 backbone.")
        return model
    except Exception as exc:
        print(f"Falling back to randomly initialized backbone: {exc}")
        return lraspp_mobilenet_v3_large(
            weights=None,
            weights_backbone=None,
            num_classes=num_classes,
        )


def compute_batch_metrics(logits: torch.Tensor, target: torch.Tensor):
    pred = torch.argmax(logits, dim=1)
    pixel_acc = (pred == target).float().mean().item()

    ious = []
    dices = []
    for class_id in range(NUM_CLASSES):
        pred_mask = pred == class_id
        target_mask = target == class_id
        intersection = (pred_mask & target_mask).sum().item()
        union = (pred_mask | target_mask).sum().item()
        pred_count = pred_mask.sum().item()
        target_count = target_mask.sum().item()

        if union > 0:
            ious.append(intersection / union)
        if pred_count + target_count > 0:
            dices.append((2.0 * intersection) / (pred_count + target_count))

    mean_iou = float(np.mean(ious)) if ious else 0.0
    mean_dice = float(np.mean(dices)) if dices else 0.0
    return mean_iou, mean_dice, pixel_acc


def run_epoch(model, loader, optimizer, device, scaler=None, train=True):
    model.train(train)
    losses = []
    ious = []
    dices = []
    pixel_accs = []
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    autocast_enabled = scaler is not None and device.type == "cuda"

    iterator = tqdm(loader, leave=False, unit="batch")
    for images, masks, _ in iterator:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast("cuda", enabled=autocast_enabled):
                output = model(images)["out"]
                loss = criterion(output, masks)

            if train:
                if scaler is not None and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        iou, dice, pixel_acc = compute_batch_metrics(output.detach(), masks)
        losses.append(loss.item())
        ious.append(iou)
        dices.append(dice)
        pixel_accs.append(pixel_acc)
        iterator.set_postfix(loss=f"{loss.item():.4f}", miou=f"{iou:.4f}")

    return {
        "loss": float(np.mean(losses)),
        "miou": float(np.mean(ious)),
        "dice": float(np.mean(dices)),
        "pixel_acc": float(np.mean(pixel_accs)),
    }


def benchmark_inference(model, dataset, device, num_warmup=3, num_iters=10):
    model.eval()
    images = torch.stack([dataset[i][0] for i in range(min(4, len(dataset)))], dim=0).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()

    with torch.inference_mode():
        for _ in range(num_warmup):
            _ = model(images)["out"]
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(num_iters):
            _ = model(images)["out"]
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    avg_batch_ms = (elapsed / num_iters) * 1000.0
    avg_image_ms = avg_batch_ms / images.shape[0]
    return avg_batch_ms, avg_image_ms


def safe_metric(value):
    if isinstance(value, (np.floating, float)) and np.isnan(value):
        return None
    return float(value)


def save_history(history, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    epochs = range(1, len(history["train_loss"]) + 1)
    plots = [
        ("loss", "Loss"),
        ("miou", "Mean IoU"),
        ("dice", "Mean Dice"),
        ("pixel_acc", "Pixel Accuracy"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (key, title) in zip(axes.flatten(), plots):
        ax.plot(epochs, history[f"train_{key}"], label="train")
        ax.plot(epochs, history[f"val_{key}"], label="val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train offroad segmentation model")
    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=script_dir / "Offroad_Segmentation_Training_Dataset",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=script_dir / "artifacts",
    )
    parser.add_argument(
        "--resume_model",
        type=Path,
        default=None,
        help="Optional path to a saved model checkpoint to continue training from",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = SegmentationDataset(
        args.dataset_root / "train",
        image_size=(args.height, args.width),
        augment=True,
    )
    val_dataset = SegmentationDataset(
        args.dataset_root / "val",
        image_size=(args.height, args.width),
        augment=False,
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    model = create_model(NUM_CLASSES).to(device)
    if args.resume_model is not None and args.resume_model.exists():
        state_dict = torch.load(args.resume_model, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Resumed model weights from {args.resume_model}")
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_miou": [],
        "val_miou": [],
        "train_dice": [],
        "val_dice": [],
        "train_pixel_acc": [],
        "val_pixel_acc": [],
    }

    best_miou = -1.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = args.output_dir / "best_segmentation_model.pth"
    last_model_path = args.output_dir / "last_segmentation_model.pth"

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_metrics = run_epoch(model, train_loader, optimizer, device, scaler=scaler, train=True)
        val_metrics = run_epoch(model, val_loader, optimizer, device, scaler=None, train=False)
        scheduler.step()

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_miou"].append(train_metrics["miou"])
        history["val_miou"].append(val_metrics["miou"])
        history["train_dice"].append(train_metrics["dice"])
        history["val_dice"].append(val_metrics["dice"])
        history["train_pixel_acc"].append(train_metrics["pixel_acc"])
        history["val_pixel_acc"].append(val_metrics["pixel_acc"])

        print(
            "train_loss={:.4f} val_loss={:.4f} train_mIoU={:.4f} val_mIoU={:.4f} "
            "val_dice={:.4f} val_acc={:.4f}".format(
                train_metrics["loss"],
                val_metrics["loss"],
                train_metrics["miou"],
                val_metrics["miou"],
                val_metrics["dice"],
                val_metrics["pixel_acc"],
            )
        )

        torch.save(model.state_dict(), last_model_path)
        if val_metrics["miou"] > best_miou:
            best_miou = val_metrics["miou"]
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved new best checkpoint to {best_model_path}")

    save_history(history, args.output_dir)

    benchmark_batch_ms, benchmark_image_ms = benchmark_inference(model, val_dataset, device)
    summary = {
        "best_val_miou": safe_metric(best_miou),
        "final_val_loss": safe_metric(history["val_loss"][-1]),
        "final_val_dice": safe_metric(history["val_dice"][-1]),
        "final_val_pixel_acc": safe_metric(history["val_pixel_acc"][-1]),
        "avg_batch_inference_ms": safe_metric(benchmark_batch_ms),
        "avg_image_inference_ms": safe_metric(benchmark_image_ms),
        "image_size": [args.height, args.width],
        "batch_size": args.batch_size,
        "epochs": args.epochs,
    }
    with open(args.output_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
