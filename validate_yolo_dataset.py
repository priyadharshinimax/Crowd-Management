from __future__ import annotations

from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])


def validate_split(root: Path, split: str) -> tuple[int, int]:
    images_dir = root / "images" / split
    labels_dir = root / "labels" / split

    images = collect_images(images_dir)
    if not images:
        return 0, 0

    missing_labels = 0
    for image_path in images:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels += 1

    return len(images), missing_labels


def main() -> None:
    root = Path("data").resolve()
    print(f"Dataset root: {root}")

    total_images = 0
    total_missing_labels = 0

    for split in ("train", "val", "test"):
        image_count, missing_labels = validate_split(root, split)
        total_images += image_count
        total_missing_labels += missing_labels
        print(f"{split}: images={image_count}, missing_labels={missing_labels}")

    if total_images == 0:
        print("No dataset images found. Prepare dataset first.")
        return

    if total_missing_labels > 0:
        print("Dataset validation failed: missing label files detected.")
        raise SystemExit(1)

    print("Dataset validation passed.")


if __name__ == "__main__":
    main()