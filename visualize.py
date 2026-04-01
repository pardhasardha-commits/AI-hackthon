import argparse
from pathlib import Path

import cv2
import numpy as np


def build_color_map(unique_values):
    rng = np.random.default_rng(42)
    return {value: rng.integers(0, 255, size=3, dtype=np.uint8) for value in unique_values}


# def colorize_image(image: np.ndarray, color_map: dict) -> np.ndarray:
#     output = np.zeros((*image.shape[:2], 3), dtype=np.uint8)
#     for value, color in color_map.items():
#         output[image == value] = color
#     return output
def colorize_image(image: np.ndarray, color_map: dict) -> np.ndarray:
    # If image is RGB, convert to single channel
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    output = np.zeros((*image.shape, 3), dtype=np.uint8)

    for value, color in color_map.items():
        mask = (image == value)
        output[mask] = color

    return output


def main():
    parser = argparse.ArgumentParser(description="Colorize grayscale/label mask images in a folder")
    parser.add_argument("input_folder", type=Path, help="Folder containing masks to colorize")
    parser.add_argument(
        "--output_folder",
        type=Path,
        default=None,
        help="Output folder for colorized masks (defaults to <input>/colorized)",
    )
    args = parser.parse_args()

    output_folder = args.output_folder or (args.input_folder / "colorized")
    output_folder.mkdir(parents=True, exist_ok=True)

    image_extensions = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
    image_files = sorted(
        [
            file_path
            for file_path in args.input_folder.iterdir()
            if file_path.is_file() and file_path.suffix.lower() in image_extensions
        ]
    )

    if not image_files:
        raise FileNotFoundError(f"No supported images found in {args.input_folder}")

    all_values = set()
    raw_images = []
    for image_file in image_files:
        image = cv2.imread(str(image_file), cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"Skipped unreadable file: {image_file.name}")
            continue
        raw_images.append((image_file, image))
        all_values.update(np.unique(image).tolist())

    color_map = build_color_map(sorted(all_values))
    print(f"Found {len(raw_images)} image files and {len(color_map)} unique values")

    for image_file, image in raw_images:
        colorized = colorize_image(image, color_map)
        output_path = output_folder / f"{image_file.stem}.png"
        cv2.imwrite(str(output_path), colorized)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
