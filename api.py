from __future__ import annotations

import json
import os
import tempfile
import time
from collections import defaultdict, deque
from io import BytesIO
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from analysis import CrowdAnalyzer
# Database import may fail in some environments (SQLAlchemy / Python version mismatch).
# Import in a try/except and provide lightweight fallbacks so the API can still run.
try:
    from database import DB_PATH, create_record, get_latest_record, get_recent_records, get_session, verify_database
except Exception:
    from contextlib import contextmanager
    from dataclasses import dataclass
    from datetime import datetime

    FALLBACK_STORE_PATH = Path(__file__).resolve().parent / "data" / "api_records.json"
    FALLBACK_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    DB_PATH = str(FALLBACK_STORE_PATH)

    @dataclass
    class _RecordStub:
        id: int
        timestamp: datetime
        count: int
        density: str
        prediction: str
        alert: str | None
        confidence: float | None = None

    def _load_fallback_records() -> list[dict]:
        try:
            if not FALLBACK_STORE_PATH.exists():
                return []
            with FALLBACK_STORE_PATH.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_fallback_records(records: list[dict]) -> None:
        with FALLBACK_STORE_PATH.open("w", encoding="utf-8") as handle:
            json.dump(records, handle, ensure_ascii=False, indent=2)

    def _stub_from_record(record: dict) -> _RecordStub:
        timestamp_value = record.get("timestamp")
        try:
            timestamp = datetime.fromisoformat(timestamp_value) if isinstance(timestamp_value, str) else datetime.now()
        except Exception:
            timestamp = datetime.now()

        return _RecordStub(
            id=int(record.get("id") or 0),
            timestamp=timestamp,
            count=int(record.get("count") or 0),
            density=str(record.get("density") or "LOW"),
            prediction=str(record.get("prediction") or "Stable"),
            alert=record.get("alert"),
            confidence=record.get("confidence"),
        )

    def create_record(db, count: int, density: str, prediction: str, alert: str | None, confidence: float | None = None):
        records = _load_fallback_records()
        next_id = (max((int(item.get("id") or 0) for item in records), default=0) + 1) if records else 1
        record = {
            "id": next_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "count": int(count),
            "density": density or "LOW",
            "prediction": prediction or "Stable",
            "alert": alert,
            "confidence": confidence,
        }
        records.insert(0, record)
        _save_fallback_records(records[:500])
        return _stub_from_record(record)

    def get_latest_record(db):
        records = _load_fallback_records()
        return _stub_from_record(records[0]) if records else None

    def get_recent_records(db, limit: int = 50):
        records = _load_fallback_records()[:limit]
        return [_stub_from_record(record) for record in records]

    @contextmanager
    def get_session():
        yield None

    def verify_database() -> bool:
        return True
from detection import CrowdDetector


@dataclass
class RecordDTO:
    id: int
    timestamp: str
    count: int
    density: str
    prediction: str
    alert: str | None
    confidence: float | None = None


def to_record_dto(row) -> RecordDTO:
    # ISO string without explicit Z/offset gets parsed as local time correctly
    return RecordDTO(
        id=row.id,
        timestamp=row.timestamp.isoformat()[:19], # Strip microseconds and offset to force local parsing
        count=row.count,
        density=row.density,
        prediction=row.prediction,
        alert=row.alert,
        confidence=row.confidence,
    )


detector = CrowdDetector()
analyzer = CrowdAnalyzer(history_size=30)

# Track last persisted timestamp per source key for interval-based DB writes.
_LAST_PERSISTED_AT: dict[str, float] = {}
_SOURCE_COUNTS: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=12))

app = FastAPI(title="Crowd Management Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    db_ok = verify_database()
    model_summary = detector.get_model_summary()
    return {
        "status": "ok" if db_ok else "warning",
        "model": model_summary.get("default"),
        "models": model_summary,
        "db_path": DB_PATH,
        "database": "connected" if db_ok else "disconnected"
    }


@app.get("/")
def root():
    return {
        "name": "Crowd Management Backend",
        "status": "running",
        "docs": "/docs",
    }


def decode_image(raw: bytes):
    """
    Decode uploaded image bytes into an OpenCV BGR frame.
    Uses OpenCV first and falls back to Pillow for broader format support.
    """
    np_bytes = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(np_bytes, cv2.IMREAD_COLOR)
    if frame is not None:
        return frame

    try:
        pil_image = Image.open(BytesIO(raw)).convert("RGB")
        rgb = np.array(pil_image)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError):
        return None


def _analyze_frame_and_maybe_persist(
    frame,
    *,
    source: str,
    persist: bool,
    save_interval_seconds: int,
    max_frame_side: int,
    quality_profile: str,
    model_imgsz: int | None,
    conf_override: float | None,
    iou_override: float | None,
    augment_override: bool | None,
    min_box_area_ratio_override: float | None = None,
    smoothing_window: int,
    use_trend_prediction: bool = True,
):
    source_lower = source.lower()
    is_video_source = source_lower.startswith("video")
    is_webcam_source = source_lower.startswith("webcam")

    # Use the person detector for images, videos, and webcam captures.
    detector_mode = "accurate"
    effective_quality_profile = quality_profile if quality_profile in {"fast", "balanced", "accurate"} else "accurate"
    _annotated_frame, count, stats = detector.process_frame_with_stats(
        frame,
        max_frame_side=max_frame_side,
        quality_profile=effective_quality_profile,
        model_imgsz=model_imgsz,
        conf_override=conf_override,
        iou_override=iou_override,
        augment_override=augment_override,
        min_box_area_ratio_override=min_box_area_ratio_override,
        inference_mode=detector_mode,
    )

    # For one-off uploads, run a more sensitive second pass when the first pass
    # looks suspiciously sparse. This favors recall for obvious crowd photos.
    is_stream_source = is_video_source or source_lower.startswith("webcam")
    corrected_count = int(count)
    fallback_face_count = 0
    count_source = "person-detector"
    if not is_stream_source:
        avg_confidence = float(stats.get("avg_confidence") or 0.0)
        max_confidence = float(stats.get("max_confidence") or 0.0)
        suspicious_sparse_scene = (
            corrected_count == 0
            or corrected_count <= 10
            and avg_confidence <= 0.45
            and max_confidence <= 0.65
        )
        if suspicious_sparse_scene:
            fallback_conf = min(float(conf_override) if conf_override is not None else 0.18, 0.12)
            _fallback_annotated, fallback_count, fallback_stats = detector.process_frame_with_stats(
                frame,
                max_frame_side=max_frame_side,
                quality_profile=effective_quality_profile,
                model_imgsz=model_imgsz,
                conf_override=fallback_conf,
                iou_override=iou_override,
                augment_override=True,
                min_box_area_ratio_override=0.00001,
                inference_mode=detector_mode,
            )
            if int(fallback_count) > corrected_count:
                corrected_count = int(fallback_count)
                stats = fallback_stats

        if corrected_count <= 3:
            _, face_count, _face_stats = detector.detect_faces_with_stats(
                frame,
                max_frame_side=max_frame_side,
                require_face_features=False,
            )
            fallback_face_count = int(face_count)
            if fallback_face_count > corrected_count:
                corrected_count = fallback_face_count
                count_source = "face-fallback"

    # Temporal smoothing is helpful for person-stream analytics.
    smooth_size = max(1, int(smoothing_window))
    if smooth_size > 1:
        history = _SOURCE_COUNTS[source]
        history.append(int(corrected_count))
        recent = list(history)[-smooth_size:]
        smoothed_count = int(round(float(np.mean(recent)))) if recent else int(corrected_count)
    else:
        smoothed_count = int(corrected_count)

    density = analyzer.get_density(smoothed_count)

    # Trend prediction is meaningful for continuous streams (video/webcam),
    # not for isolated one-off image uploads.
    if use_trend_prediction:
        analyzer.update_history(smoothed_count)
        prediction = analyzer.get_prediction()
    else:
        prediction = "Stable"

    alert = analyzer.check_alert(density, count=smoothed_count, prediction=prediction)
    if alert:
        if density == "HIGH":
            alert_mechanism = "capacity-threshold"
        elif density == "MEDIUM" and prediction == "Increasing":
            alert_mechanism = "growth-trend"
        else:
            alert_mechanism = "near-capacity"
    else:
        alert_mechanism = "none"
    avg_confidence = stats.get("avg_confidence", 0.0)
    now_ts = time.time()
    analyzed_at = datetime.now().isoformat()[:19]  # Changed to naive local ISO to match JS local timezone parsing

    result = {
        "count": smoothed_count,
        "raw_count": int(count),
        "corrected_count": int(corrected_count),
        "density": density,
        "prediction": prediction,
        "alert": alert,
        "alert_mechanism": alert_mechanism,
        "confidence": {**stats, "class_filter": "person-only"},
        "fallback_face_count": fallback_face_count,
        "count_source": count_source,
        "quality_profile": effective_quality_profile,
        "requested_quality_profile": quality_profile,
        "detector_mode": detector_mode,
        "model_path": stats.get("model_path"),
        "persisted": False,
        "analyzed_at": analyzed_at,
        "source": source,
        "save_interval_seconds": save_interval_seconds,
        "should_persist_now": False,
        "smoothing_window": smooth_size,
    }

    if not persist:
        return result

    # Use the local time string format for persistence
    last_saved = _LAST_PERSISTED_AT.get(source)
    should_persist = (
        save_interval_seconds == 0
        or last_saved is None
        or (now_ts - last_saved) >= save_interval_seconds
    )
    result["should_persist_now"] = should_persist

    if should_persist:
        with get_session() as db:
            row = create_record(
                db,
                count=smoothed_count,
                density=density,
                prediction=prediction,
                alert=alert,
                confidence=avg_confidence,
            )
            _LAST_PERSISTED_AT[source] = now_ts
            result["persisted"] = True
            result["record"] = asdict(to_record_dto(row))

    return result


@app.get("/records")
def list_records(limit: int = Query(default=100, ge=1, le=500)):
    with get_session() as db:
        rows = get_recent_records(db, limit=limit)
        return {"items": [asdict(to_record_dto(row)) for row in rows], "count": len(rows)}


@app.get("/records/latest")
def latest_record():
    with get_session() as db:
        row = get_latest_record(db)
        if not row:
            return JSONResponse(status_code=404, content={"detail": "No records found"})
        return asdict(to_record_dto(row))


@app.post("/analyze-image")
async def analyze_image(
    image: UploadFile = File(...),
    persist: bool = Query(default=True, description="Save analysis result to database"),
    source_key: str = Query(default="upload", description="Logical source id: upload/webcam/camera-1"),
    save_interval_seconds: int = Query(
        default=0,
        ge=0,
        le=86400,
        description="If >0, persist only once per source_key in this interval",
    ),
    max_frame_side: int = Query(default=1600, ge=320, le=2160),
    quality_profile: str = Query(default="accurate", pattern="^(fast|balanced|accurate)$"),
    model_imgsz: int | None = Query(default=None, ge=320, le=1920),
    conf_override: float | None = Query(default=None, ge=0.05, le=0.95),
    iou_override: float | None = Query(default=None, ge=0.05, le=0.95),
    augment_override: bool | None = Query(default=None),
    min_box_area_ratio: float | None = Query(default=None, ge=0.000001, le=0.01),
    smoothing_window: int = Query(default=1, ge=1, le=12),
):
    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    frame = decode_image(raw)
    if frame is None:
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid or unsupported image payload. "
                "Use JPG, PNG, or WEBP (HEIC may fail without extra codec support)."
            ),
        )

    source = source_key.strip() or "upload"
    is_webcam_source = source.lower().startswith("webcam")
    use_trend_prediction = is_webcam_source

    # For single uploaded images, disable TTA augmentation to avoid inflated counts.
    effective_augment_override = augment_override if is_webcam_source else False
    return _analyze_frame_and_maybe_persist(
        frame,
        source=source,
        persist=persist,
        save_interval_seconds=save_interval_seconds,
        max_frame_side=max_frame_side,
        quality_profile=quality_profile,
        model_imgsz=model_imgsz,
        conf_override=conf_override,
        iou_override=iou_override,
        augment_override=effective_augment_override,
        min_box_area_ratio_override=min_box_area_ratio,
        smoothing_window=smoothing_window,
        use_trend_prediction=use_trend_prediction,
    )


@app.post("/analyze-video")
async def analyze_video(
    video: UploadFile = File(...),
    persist: bool = Query(default=True, description="Save sampled video analysis to database"),
    source_key: str = Query(default="video-upload", description="Logical source id for this video stream"),
    save_interval_seconds: int = Query(default=30, ge=0, le=86400),
    sample_every_n_frames: int = Query(default=15, ge=1, le=600),
    max_frame_side: int = Query(default=1440, ge=320, le=2160),
    quality_profile: str = Query(default="accurate", pattern="^(fast|balanced|accurate)$"),
    model_imgsz: int | None = Query(default=None, ge=320, le=1920),
    conf_override: float | None = Query(default=None, ge=0.05, le=0.95),
    iou_override: float | None = Query(default=None, ge=0.05, le=0.95),
    augment_override: bool | None = Query(default=None),
    smoothing_window: int = Query(default=5, ge=1, le=12),
    max_samples: int = Query(default=500, ge=10, le=5000),
):
    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
    temp_path = None

    try:
        bytes_written = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                temp.write(chunk)
                bytes_written += len(chunk)
            temp_path = temp.name

        if bytes_written == 0:
            raise HTTPException(status_code=400, detail="Uploaded video is empty")

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Unable to open uploaded video")

        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sampled_frames = 0
        frame_index = 0
        counts: list[int] = []
        persisted_points = 0
        timeline: list[dict] = []
        source = source_key.strip() or "video-upload"
        last_result = None

        adaptive_step = sample_every_n_frames
        if total_frames > 0:
            approx_step = int(np.ceil(total_frames / float(max_samples)))
            adaptive_step = max(sample_every_n_frames, approx_step)

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % adaptive_step == 0:
                analysis = _analyze_frame_and_maybe_persist(
                    frame,
                    source=source,
                    persist=persist,
                    save_interval_seconds=save_interval_seconds,
                    max_frame_side=max_frame_side,
                    quality_profile=quality_profile,
                    model_imgsz=model_imgsz,
                    conf_override=conf_override,
                    iou_override=iou_override,
                    augment_override=augment_override,
                    min_box_area_ratio_override=None,
                    smoothing_window=smoothing_window,
                )
                sampled_frames += 1
                counts.append(int(analysis["count"]))
                if analysis.get("persisted"):
                    persisted_points += 1

                if len(timeline) < 200:
                    timestamp_seconds = (frame_index / fps) if fps > 0 else None
                    timeline.append(
                        {
                            "frame": frame_index,
                            "time_seconds": timestamp_seconds,
                            "count": analysis["count"],
                            "density": analysis["density"],
                            "prediction": analysis["prediction"],
                            "persisted": analysis["persisted"],
                        }
                    )

                last_result = analysis

            frame_index += 1

        cap.release()

        if sampled_frames == 0:
            raise HTTPException(status_code=400, detail="No analyzable frames in uploaded video")

        return {
            "source": source,
            "analyzed_at": datetime.now().isoformat()[:19],
            "video": {
                "filename": video.filename,
                "fps": fps,
                "total_frames": total_frames,
                "sample_every_n_frames": sample_every_n_frames,
                "effective_sample_step": adaptive_step,
                "sampled_frames": sampled_frames,
                "uploaded_bytes": bytes_written,
                "quality_profile": quality_profile,
                "model_imgsz": model_imgsz,
            },
            "summary": {
                "avg_count": float(np.mean(counts)) if counts else 0.0,
                "max_count": int(max(counts)) if counts else 0,
                "min_count": int(min(counts)) if counts else 0,
                "persisted_points": persisted_points,
                "last_density": last_result["density"] if last_result else None,
                "last_prediction": last_result["prediction"] if last_result else None,
                "last_alert": last_result["alert"] if last_result else None,
                "last_alert_mechanism": last_result.get("alert_mechanism") if last_result else None,
            },
            "timeline": timeline,
        }
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
