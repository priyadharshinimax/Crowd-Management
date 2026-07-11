from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate person-only YOLO labels from images using a pretrained model"
    )
    parser.add_argument(
        "--source-images",
        default="data/source/images",
        help="Folder containing source images",
    )
    parser.add_argument(
        "--output-labels",
        default="data/source/labels",
        help="Folder to write generated YOLO .txt labels",
    )
    parser.add_argument(
        "--model",
        default="yolov8s.pt",
        help="Model path for auto-labeling",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU threshold",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Inference image size",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing label files",
    )
    return parser.parse_args()


def collect_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    )


def yolo_xyxy_to_xywhn(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[float, float, float, float]:
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / w, cy / h, bw / w, bh / h


def main() -> None:
    args = parse_args()

    source_images = Path(args.source_images).resolve()
    output_labels = Path(args.output_labels).resolve()
    output_labels.mkdir(parents=True, exist_ok=True)

    images = collect_images(source_images)
    if not images:
        raise FileNotFoundError(f"No images found in: {source_images}")

    model = YOLO(args.model)

    written = 0
    skipped = 0
    for image_path in images:
        label_path = output_labels / f"{image_path.stem}.txt"
        if label_path.exists() and not args.overwrite:
            skipped += 1
            continue

        results = model(
            str(image_path),
            classes=[0],
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            verbose=False,
        )
        result = results[0]

        lines: list[str] = []
        if result.boxes is not None and result.boxes.xyxy is not None:
            xyxy = result.boxes.xyxy.cpu().numpy()
            img_h, img_w = result.orig_shape
            for box in xyxy:
                x1, y1, x2, y2 = [float(v) for v in box]
                cx, cy, bw, bh = yolo_xyxy_to_xywhn(x1, y1, x2, y2, img_w, img_h)
                if bw <= 0 or bh <= 0:
                    continue
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1

    print(f"Images scanned: {len(images)}")
    print(f"Labels written: {written}")
    print(f"Skipped existing labels: {skipped}")
    print("Done. Review labels before training for best accuracy.")


if __name__ == "__main__":
    main()
