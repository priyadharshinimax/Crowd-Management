from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "crowd_best.pt"
DEFAULT_DATA = ROOT / "data" / "crowd.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO crowd model")
    parser.add_argument("--device", default="cpu", help="Evaluation device, e.g. cpu or 0")
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()

    model_path = DEFAULT_MODEL if DEFAULT_MODEL.exists() else ROOT / "yolov8s.pt"
    model = YOLO(str(model_path))
    metrics = model.val(data=str(DEFAULT_DATA), imgsz=args.imgsz, device=args.device)
    print(metrics)


if __name__ == "__main__":
    main()