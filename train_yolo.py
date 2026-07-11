from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from deploy_best_model import main as deploy_best_model


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "crowd.yaml"
DEFAULT_MODEL = "yolov8s.pt"
DEFAULT_RESUME_MODEL = ROOT / "models" / "crowd_best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO for crowd detection")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Base model path")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Dataset yaml path")
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--imgsz", type=int, default=1536)
    parser.add_argument("--batch", default="auto", help="Batch size integer or 'auto'")
    parser.add_argument("--device", default="cpu", help="Training device, e.g. cpu or 0")
    parser.add_argument("--name", default="crowd_yolov8_finetune")
    parser.add_argument("--lr0", type=float, default=0.0015, help="Initial learning rate for fine-tuning")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final LR factor")
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument(
        "--resume-best",
        action="store_true",
        help="Resume from models/crowd_best.pt when available",
    )
    args = parser.parse_args()

    model_path = str(DEFAULT_RESUME_MODEL if args.resume_best and DEFAULT_RESUME_MODEL.exists() else args.model)
    model = YOLO(model_path)

    batch_value = 0 if str(args.batch).strip().lower() == "auto" else int(args.batch)

    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch_value,
        device=args.device,
        patience=30,
        cache=True,
        pretrained=True,
        project=str(ROOT / "runs"),
        name=args.name,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=args.lrf,
        weight_decay=args.weight_decay,
        cos_lr=True,
        close_mosaic=12,
        degrees=4.0,
        translate=0.08,
        scale=0.45,
        perspective=0.0006,
        fliplr=0.5,
        hsv_h=0.012,
        hsv_s=0.6,
        hsv_v=0.35,
    )

    metrics = model.val(data=str(args.data), imgsz=args.imgsz, device=args.device)
    print(f"Trained from: {model_path}")
    print(f"Batch used: {batch_value}")
    print(metrics)
    deploy_best_model()


if __name__ == "__main__":
    main()