from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "runs" / "crowd_yolov8_finetune" / "weights" / "best.pt"
DEFAULT_TARGET = ROOT / "models" / "crowd_best.pt"


def main() -> None:
    source = DEFAULT_SOURCE
    if not source.exists():
        candidates = sorted(
            ROOT.glob("runs/**/weights/best.pt"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError("No trained best.pt found under runs/**/weights/")
        source = candidates[0]

    DEFAULT_TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, DEFAULT_TARGET)
    print(f"Deployed {source} -> {DEFAULT_TARGET}")


if __name__ == "__main__":
    main()