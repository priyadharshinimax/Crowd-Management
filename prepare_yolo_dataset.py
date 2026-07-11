from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a YOLOv8 crowd detection dataset")
    parser.add_argument("--source-images", required=True, help="Folder containing labeled source images")
    parser.add_argument("--source-labels", required=True, help="Folder containing YOLO label .txt files")
    parser.add_argument("--output-dir", default="data", help="Output dataset root (default: data)")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits")
    return parser.parse_args()


def ensure_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = round(train_ratio + val_ratio + test_ratio, 6)
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train-ratio + val-ratio + test-ratio must equal 1.0")


def copy_pair(image_path: Path, label_path: Path, output_images_dir: Path, output_labels_dir: Path) -> None:
    shutil.copy2(image_path, output_images_dir / image_path.name)
    shutil.copy2(label_path, output_labels_dir / label_path.name)


def main() -> None:
    args = parse_args()
    ensure_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    source_images = Path(args.source_images).expanduser().resolve()
    source_labels = Path(args.source_labels).expanduser().resolve()
    output_root = Path(args.output_dir).expanduser().resolve()

    if not source_images.exists():
        raise FileNotFoundError(f"Images folder not found: {source_images}")
    if not source_labels.exists():
        raise FileNotFoundError(f"Labels folder not found: {source_labels}")

    image_files = sorted(
        [path for path in source_images.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    )
    if not image_files:
        raise FileNotFoundError(f"No image files found in {source_images}")

    paired_items: list[tuple[Path, Path]] = []
    for image_path in image_files:
        label_path = source_labels / f"{image_path.stem}.txt"
        if label_path.exists():
            paired_items.append((image_path, label_path))

    if not paired_items:
        raise FileNotFoundError("No matching image/label pairs were found")

    random.seed(args.seed)
    random.shuffle(paired_items)

    total = len(paired_items)
    train_count = int(total * args.train_ratio)
    val_count = int(total * args.val_ratio)
    test_count = total - train_count - val_count

    splits = {
        "train": paired_items[:train_count],
        "val": paired_items[train_count:train_count + val_count],
        "test": paired_items[train_count + val_count:],
    }

    for split_name in ("train", "val", "test"):
        (output_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    for split_name, items in splits.items():
        output_images_dir = output_root / "images" / split_name
        output_labels_dir = output_root / "labels" / split_name
        for image_path, label_path in items:
            copy_pair(image_path, label_path, output_images_dir, output_labels_dir)

    print(f"Prepared dataset at {output_root}")
    print(f"Train: {train_count}, Val: {val_count}, Test: {test_count}")


if __name__ == "__main__":
    main()