from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "crowd.yaml"
DEFAULT_MODEL = ROOT / "models" / "crowd_best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for YOLO crowd model")
    parser.add_argument("--model", default=str(DEFAULT_MODEL if DEFAULT_MODEL.exists() else ROOT / "yolov8s.pt"))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", default="cpu", help="Tuning device, e.g. cpu or 0")
    parser.add_argument("--name", default="crowd_yolov8_tune")
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.tune(
        data=str(args.data),
        iterations=args.iterations,
        epochs=args.epochs,
        imgsz=args.imgsz,
        optimizer="AdamW",
        project=str(ROOT / "runs"),
        name=args.name,
        plots=True,
        save=True,
        val=True,
        device=args.device,
    )
    print(results)


if __name__ == "__main__":
    main()
