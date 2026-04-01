"""
Evaluate a trained offroad segmentation model and save prediction artifacts.
"""

import argparse
import json
import time
from pathlib import Path

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / ".torch_cache"))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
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
CLASS_NAMES = [
    "Background",
    "Trees",
    "Lush Bushes",
    "Dry Grass",
    "Dry Bushes",
    "Ground Clutter",
    "Logs",
    "Rocks",
    "Landscape",
    "Sky",
]
COLOR_PALETTE = np.array(
    [
        [0, 0, 0],
        [34, 139, 34],
        [0, 255, 0],
        [210, 180, 140],
        [139, 90, 43],
        [128, 128, 0],
        [139, 69, 19],
        [128, 128, 128],
        [160, 82, 45],
        [135, 206, 235],
    ],
    dtype=np.uint8,
)
NUM_CLASSES = len(CLASS_NAMES)


def convert_mask(mask: Image.Image) -> Image.Image:
    arr = np.array(mask, dtype=np.uint16)
    converted = np.zeros(arr.shape, dtype=np.uint8)
    for raw_value, class_id in VALUE_MAP.items():
        converted[arr == raw_value] = class_id
    return Image.fromarray(converted, mode="L")


class SegmentationDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir: Path, image_size=(320, 576)):
        self.image_dir = root_dir / "Color_Images"
        self.mask_dir = root_dir / "Segmentation"
        self.image_size = image_size
        self.ids = sorted([p.name for p in self.image_dir.glob("*.png")])
        if not self.ids:
            raise FileNotFoundError(f"No PNG images found in {self.image_dir}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        image_id = self.ids[idx]
        image = Image.open(self.image_dir / image_id).convert("RGB")
        mask = convert_mask(Image.open(self.mask_dir / image_id))

        image = TF.resize(image, self.image_size, interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, self.image_size, interpolation=InterpolationMode.NEAREST)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(
            image_tensor,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        mask_tensor = torch.as_tensor(np.array(mask, dtype=np.int64))
        return image_tensor, mask_tensor, image_id


def create_model(model_path: Path, device: torch.device):
    model = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=NUM_CLASSES)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    return COLOR_PALETTE[mask]


def denormalize(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.cpu().numpy()
    image = np.moveaxis(image, 0, -1)
    image = image * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    image = np.clip(image, 0, 1)
    return (image * 255).astype(np.uint8)


def compute_metrics(pred: torch.Tensor, target: torch.Tensor):
    pixel_acc = (pred == target).float().mean().item()
    class_ious = []
    class_dices = []
    for class_id in range(NUM_CLASSES):
        pred_mask = pred == class_id
        target_mask = target == class_id
        intersection = (pred_mask & target_mask).sum().item()
        union = (pred_mask | target_mask).sum().item()
        pred_count = pred_mask.sum().item()
        target_count = target_mask.sum().item()

        class_ious.append(intersection / union if union else float("nan"))
        class_dices.append(
            (2.0 * intersection) / (pred_count + target_count)
            if (pred_count + target_count)
            else float("nan")
        )

    mean_iou = float(np.nanmean(class_ious))
    mean_dice = float(np.nanmean(class_dices))
    return mean_iou, mean_dice, pixel_acc, class_ious, class_dices


def benchmark(model, sample_batch, device, num_warmup=3, num_iters=20):
    sample_batch = sample_batch.to(device)
    with torch.inference_mode():
        for _ in range(num_warmup):
            _ = model(sample_batch)["out"]
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(num_iters):
            _ = model(sample_batch)["out"]
        if device.type == "cuda":
            torch.cuda.synchronize()
    total = time.perf_counter() - start
    batch_ms = (total / num_iters) * 1000.0
    image_ms = batch_ms / sample_batch.shape[0]
    return batch_ms, image_ms


def safe_metric(value):
    if isinstance(value, (np.floating, float)) and np.isnan(value):
        return None
    return float(value)


def format_metric(value):
    return "N/A" if value is None else f"{value:.4f}"


def save_comparison(output_path: Path, image_tensor, gt_mask, pred_mask, title: str):
    image = denormalize(image_tensor)
    gt_color = mask_to_color(gt_mask.cpu().numpy().astype(np.uint8))
    pred_color = mask_to_color(pred_mask.cpu().numpy().astype(np.uint8))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(image)
    axes[0].set_title("Input")
    axes[1].imshow(gt_color)
    axes[1].set_title("Ground Truth")
    axes[2].imshow(pred_color)
    axes[2].set_title("Prediction")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Evaluate offroad segmentation model")
    parser.add_argument(
        "--model_path",
        type=Path,
        default=script_dir / "artifacts" / "best_segmentation_model.pth",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=script_dir / "Offroad_Segmentation_testImages",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=script_dir / "predictions",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = args.output_dir / "masks"
    masks_color_dir = args.output_dir / "masks_color"
    comparisons_dir = args.output_dir / "comparisons"
    masks_dir.mkdir(exist_ok=True)
    masks_color_dir.mkdir(exist_ok=True)
    comparisons_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = SegmentationDataset(args.data_dir, image_size=(args.height, args.width))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    print(f"Loaded {len(dataset)} samples from {args.data_dir}")

    model = create_model(args.model_path, device)
    print(f"Loaded model from {args.model_path}")

    metric_rows = []
    all_class_ious = []
    all_class_dices = []
    sample_batch = None

    with torch.inference_mode():
        for batch_idx, (images, masks, image_ids) in enumerate(tqdm(loader, desc="Evaluating", unit="batch")):
            if sample_batch is None:
                sample_batch = images[: min(4, images.shape[0])].clone()

            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)["out"]
            preds = torch.argmax(logits, dim=1)

            for i in range(images.shape[0]):
                mean_iou, mean_dice, pixel_acc, class_ious, class_dices = compute_metrics(preds[i], masks[i])
                metric_rows.append(
                    {
                        "image_id": image_ids[i],
                        "mean_iou": mean_iou,
                        "mean_dice": mean_dice,
                        "pixel_accuracy": pixel_acc,
                    }
                )
                all_class_ious.append(class_ious)
                all_class_dices.append(class_dices)

                base_name = Path(image_ids[i]).stem
                pred_mask = preds[i].cpu().numpy().astype(np.uint8)
                Image.fromarray(pred_mask).save(masks_dir / f"{base_name}_pred.png")
                pred_color = mask_to_color(pred_mask)
                cv2.imwrite(
                    str(masks_color_dir / f"{base_name}_pred_color.png"),
                    cv2.cvtColor(pred_color, cv2.COLOR_RGB2BGR),
                )

                flat_index = batch_idx * args.batch_size + i
                if flat_index < args.num_samples:
                    save_comparison(
                        comparisons_dir / f"{base_name}_comparison.png",
                        images[i].cpu(),
                        masks[i].cpu(),
                        preds[i].cpu(),
                        image_ids[i],
                    )

    mean_iou = float(np.mean([row["mean_iou"] for row in metric_rows]))
    mean_dice = float(np.mean([row["mean_dice"] for row in metric_rows]))
    mean_pixel_acc = float(np.mean([row["pixel_accuracy"] for row in metric_rows]))
    avg_class_iou = np.array(
        [
            np.nanmean([row[class_idx] for row in all_class_ious])
            if np.any(~np.isnan([row[class_idx] for row in all_class_ious]))
            else np.nan
            for class_idx in range(NUM_CLASSES)
        ]
    )
    avg_class_dice = np.array(
        [
            np.nanmean([row[class_idx] for row in all_class_dices])
            if np.any(~np.isnan([row[class_idx] for row in all_class_dices]))
            else np.nan
            for class_idx in range(NUM_CLASSES)
        ]
    )
    batch_ms, image_ms = benchmark(model, sample_batch, device)

    summary = {
        "num_samples": len(dataset),
        "mean_iou": safe_metric(mean_iou),
        "mean_dice": safe_metric(mean_dice),
        "mean_pixel_accuracy": safe_metric(mean_pixel_acc),
        "avg_batch_inference_ms": safe_metric(batch_ms),
        "avg_image_inference_ms": safe_metric(image_ms),
        "class_metrics": [
            {
                "class_name": class_name,
                "iou": safe_metric(avg_class_iou[idx]),
                "dice": safe_metric(avg_class_dice[idx]),
            }
            for idx, class_name in enumerate(CLASS_NAMES)
        ],
    }

    with open(args.output_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(args.output_dir / "evaluation_metrics.txt", "w", encoding="utf-8") as f:
        f.write("Evaluation Summary\n")
        f.write("==================\n")
        f.write(f"Samples: {summary['num_samples']}\n")
        f.write(f"Mean IoU: {mean_iou:.4f}\n")
        f.write(f"Mean Dice: {mean_dice:.4f}\n")
        f.write(f"Mean Pixel Accuracy: {mean_pixel_acc:.4f}\n")
        f.write(f"Average Batch Inference (ms): {batch_ms:.2f}\n")
        f.write(f"Average Image Inference (ms): {image_ms:.2f}\n\n")
        for class_metric in summary["class_metrics"]:
            f.write(
                f"{class_metric['class_name']}: IoU={format_metric(class_metric['iou'])}, "
                f"Dice={format_metric(class_metric['dice'])}\n"
            )

    plt.figure(figsize=(12, 5))
    x = np.arange(NUM_CLASSES)
    plt.bar(x - 0.2, avg_class_iou, width=0.4, label="IoU")
    plt.bar(x + 0.2, avg_class_dice, width=0.4, label="Dice")
    plt.xticks(x, CLASS_NAMES, rotation=45, ha="right")
    plt.ylabel("Score")
    plt.title("Per-Class Segmentation Metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "per_class_metrics.png", dpi=150)
    plt.close()

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
