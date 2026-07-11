import cv2
import numpy as np
import os
from pathlib import Path
from ultralytics import YOLO


def _resolve_accurate_model_path() -> str:
    env_model_path = os.getenv("YOLO_MODEL_PATH_ACCURATE") or os.getenv("YOLO_MODEL_PATH")
    if env_model_path:
        return env_model_path

    root = Path(__file__).resolve().parent
    deployed_model = root / "models" / "crowd_best.pt"
    if deployed_model.exists():
        return str(deployed_model)

    best_candidates = sorted(
        root.glob("runs/**/weights/best.pt"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if best_candidates:
        return str(best_candidates[0])

    return "yolov8m.pt"


def _resolve_realtime_model_path() -> str:
    env_model_path = os.getenv("YOLO_MODEL_PATH_REALTIME")
    if env_model_path:
        return env_model_path

    root = Path(__file__).resolve().parent
    realtime_model = root / "models" / "crowd_realtime.pt"
    if realtime_model.exists():
        return str(realtime_model)

    bundled_nano = root / "yolov8n.pt"
    if bundled_nano.exists():
        return str(bundled_nano)

    return "yolov8n.pt"


def resolve_model_path(model_path: str | None = None, inference_mode: str = "accurate") -> str:
    if model_path:
        return model_path
    if inference_mode == "realtime":
        return _resolve_realtime_model_path()
    return _resolve_accurate_model_path()

class CrowdDetector:
    def __init__(self, model_path: str | None = None):
        self.model_paths = {
            "accurate": resolve_model_path(model_path, inference_mode="accurate"),
            "realtime": resolve_model_path(None, inference_mode="realtime"),
        }
        self.model_path = self.model_paths["accurate"]
        self.models: dict[str, YOLO] = {}
        # Class 0 in COCO dataset corresponds to 'person'
        self.PERSON_CLASS_ID = 0
        self.conf_threshold = float(os.getenv("YOLO_CONF_THRESHOLD", "0.60"))
        self.iou_threshold = float(os.getenv("YOLO_IOU_THRESHOLD", "0.35"))
        self.imgsz = int(os.getenv("YOLO_IMGSZ", "1280"))
        # Keep small people boxes for crowded scenes; the API can still apply a stricter pass when needed.
        self.min_box_area_ratio = float(os.getenv("YOLO_MIN_BOX_AREA_RATIO", "0.0005"))

        self.profile_overrides = {
            "fast": {
                "conf": float(os.getenv("YOLO_CONF_FAST", "0.40")),
                "iou": float(os.getenv("YOLO_IOU_FAST", "0.50")),
                "imgsz": int(os.getenv("YOLO_IMGSZ_FAST", "736")),
                "augment": False,
            },
            "balanced": {
                "conf": float(os.getenv("YOLO_CONF_BALANCED", str(self.conf_threshold))),
                "iou": float(os.getenv("YOLO_IOU_BALANCED", str(self.iou_threshold))),
                "imgsz": int(os.getenv("YOLO_IMGSZ_BALANCED", str(self.imgsz))),
                "augment": False,
            },
            "accurate": {
                "conf": float(os.getenv("YOLO_CONF_ACCURATE", "0.60")), # Stricter threshold to reduce false positives
                "iou": float(os.getenv("YOLO_IOU_ACCURATE", "0.45")),   # Reduce duplicate overlap detections
                "imgsz": int(os.getenv("YOLO_IMGSZ_ACCURATE", "1600")), # Preserve small people at upload resolution
                "augment": os.getenv("YOLO_AUGMENT_ACCURATE", "true").strip().lower() in ("1", "true", "yes", "on"),
            },
        }

        self.face_cascade = None
        self.face_profile_cascade = None
        self.eye_cascade = None
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade is not None and not cascade.empty():
                self.face_cascade = cascade
        except Exception:
            self.face_cascade = None

        try:
            profile_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
            profile = cv2.CascadeClassifier(profile_path)
            if profile is not None and not profile.empty():
                self.face_profile_cascade = profile
        except Exception:
            self.face_profile_cascade = None

        try:
            eye_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
            eye = cv2.CascadeClassifier(eye_path)
            if eye is not None and not eye.empty():
                self.eye_cascade = eye
        except Exception:
            self.eye_cascade = None

    def get_model_summary(self) -> dict:
        return {
            "default": self.model_paths.get("accurate"),
            "accurate": self.model_paths.get("accurate"),
            "realtime": self.model_paths.get("realtime"),
            "loaded": sorted(list(self.models.keys())),
        }

    def _resize_if_needed(self, frame, max_frame_side: int):
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest <= max_frame_side:
            return frame, 1.0

        scale = max_frame_side / float(longest)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale

    def _resolve_inference_params(
        self,
        quality_profile: str = "balanced",
        override_imgsz: int | None = None,
        conf_override: float | None = None,
        iou_override: float | None = None,
        augment_override: bool | None = None,
    ):
        profile = self.profile_overrides.get(quality_profile, self.profile_overrides["balanced"])
        conf = float(profile.get("conf", self.conf_threshold))
        iou = float(profile.get("iou", self.iou_threshold))
        imgsz = int(profile.get("imgsz", self.imgsz))
        augment = bool(profile.get("augment", False))
        if conf_override is not None:
            conf = float(conf_override)
        if iou_override is not None:
            iou = float(iou_override)
        if override_imgsz is not None:
            imgsz = int(override_imgsz)
        if augment_override is not None:
            augment = bool(augment_override)
        return conf, iou, imgsz, augment

    def _get_model(self, inference_mode: str):
        mode = "realtime" if inference_mode == "realtime" else "accurate"
        cached = self.models.get(mode)
        if cached is not None:
            return cached, mode, self.model_paths[mode]

        model_path = self.model_paths[mode]
        loaded = YOLO(model_path)
        self.models[mode] = loaded
        return loaded, mode, model_path

    def _predict(self, frame, *, conf: float, iou: float, imgsz: int, augment: bool, inference_mode: str):
        model, mode, model_path = self._get_model(inference_mode)
        results = model(
            frame,
            classes=[self.PERSON_CLASS_ID],
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            augment=augment,
            verbose=False,
        )
        return results, mode, model_path

    def _extract_filtered_boxes(self, result, frame_shape, min_box_area_ratio: float | None = None):
        boxes = result.boxes
        if boxes is None or getattr(boxes, "xyxy", None) is None:
            return []

        h, w = frame_shape[:2]
        frame_area = float(max(h * w, 1))
        min_area_ratio = self.min_box_area_ratio if min_box_area_ratio is None else float(min_box_area_ratio)
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if getattr(boxes, "conf", None) is not None else np.zeros(len(xyxy))

        filtered = []
        for i, box in enumerate(xyxy):
            x1, y1, x2, y2 = [float(v) for v in box]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if (bw * bh) / frame_area < min_area_ratio:
                continue
            filtered.append((x1, y1, x2, y2, float(confs[i]) if i < len(confs) else 0.0))
        return filtered

    def _draw_boxes(self, frame, boxes):
        annotated = frame.copy()
        for x1, y1, x2, y2, conf in boxes:
            p1 = (int(x1), int(y1))
            p2 = (int(x2), int(y2))
            cv2.rectangle(annotated, p1, p2, (0, 255, 0), 2)
            cv2.putText(
                annotated,
                f"person {conf:.2f}",
                (p1[0], max(15, p1[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
        return annotated

    def _nms_face_boxes(self, boxes, overlap_threshold: float = 0.3):
        if not boxes:
            return []

        boxes = sorted(boxes, key=lambda item: (item[2] - item[0]) * (item[3] - item[1]), reverse=True)
        kept = []

        for candidate in boxes:
            x1, y1, x2, y2 = candidate
            keep = True
            area_candidate = max(1.0, (x2 - x1) * (y2 - y1))
            for existing in kept:
                ex1, ey1, ex2, ey2 = existing
                inter_x1 = max(x1, ex1)
                inter_y1 = max(y1, ey1)
                inter_x2 = min(x2, ex2)
                inter_y2 = min(y2, ey2)
                if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
                    continue
                inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                area_existing = max(1.0, (ex2 - ex1) * (ey2 - ey1))
                iou = inter_area / max(1.0, area_candidate + area_existing - inter_area)
                if iou >= overlap_threshold:
                    keep = False
                    break
            if keep:
                kept.append(candidate)

        return kept

    def _looks_like_face(self, x1: float, y1: float, x2: float, y2: float, frame_shape) -> bool:
        frame_h, frame_w = frame_shape[:2]
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)
        aspect_ratio = box_w / box_h
        if aspect_ratio < 0.55 or aspect_ratio > 1.8:
            return False

        frame_area = float(max(frame_h * frame_w, 1))
        box_area = box_w * box_h
        if box_area / frame_area < 0.0015:
            return False

        if box_area / frame_area > 0.18:
            return False

        return True

    def _has_face_features(self, gray, x1: float, y1: float, x2: float, y2: float) -> bool:
        if self.eye_cascade is None:
            return False

        h, w = gray.shape[:2]
        left = max(0, int(round(x1)))
        top = max(0, int(round(y1)))
        right = min(w, int(round(x2)))
        bottom = min(h, int(round(y2)))
        if right <= left or bottom <= top:
            return False

        roi = gray[top:bottom, left:right]
        if roi.size == 0:
            return False

        roi = cv2.equalizeHist(roi)
        roi_h, roi_w = roi.shape[:2]
        eye_region = roi[: max(1, int(roi_h * 0.72)), :]
        if eye_region.size == 0:
            return False

        eye_min_size = max(8, min(roi_w, roi_h) // 8)
        eyes = self.eye_cascade.detectMultiScale(
            eye_region,
            scaleFactor=1.08,
            minNeighbors=3,
            minSize=(eye_min_size, eye_min_size),
        )
        return len(eyes) >= 1

    def _has_skin_tone_presence(self, roi_bgr) -> bool:
        if roi_bgr is None or roi_bgr.size == 0:
            return False

        ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
        # Broad skin range in YCrCb to avoid over-rejecting in varied lighting.
        lower = np.array([0, 120, 85], dtype=np.uint8)
        upper = np.array([255, 180, 150], dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower, upper)
        ratio = float(np.count_nonzero(mask)) / float(mask.size)
        return ratio >= 0.08

    def process_frame(self, frame):
        """
        Run YOLOv8 on the given frame to detect persons.
        Returns the annotated frame and the count of persons.
        """
        conf, iou, imgsz, augment = self._resolve_inference_params()
        results, _mode, _model_path = self._predict(
            frame,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            augment=augment,
            inference_mode="accurate",
        )
        result = results[0]
        filtered_boxes = self._extract_filtered_boxes(result, frame.shape)
        count = len(filtered_boxes)
        annotated_frame = self._draw_boxes(frame, filtered_boxes)

        return annotated_frame, count

    def process_frame_with_stats(
        self,
        frame,
        max_frame_side: int = 1280,
        quality_profile: str = "balanced",
        model_imgsz: int | None = None,
        conf_override: float | None = None,
        iou_override: float | None = None,
        augment_override: bool | None = None,
        min_box_area_ratio_override: float | None = None,
        inference_mode: str = "accurate",
    ):
        """
        Run YOLOv8 and return count plus confidence statistics for quick quality checks.
        """
        resized, scale = self._resize_if_needed(frame, max_frame_side=max_frame_side)
        conf, iou, imgsz, augment = self._resolve_inference_params(
            quality_profile=quality_profile,
            override_imgsz=model_imgsz,
            conf_override=conf_override,
            iou_override=iou_override,
            augment_override=augment_override,
        )
        results, mode, model_path = self._predict(
            resized,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            augment=augment,
            inference_mode=inference_mode,
        )
        result = results[0]

        filtered_boxes = self._extract_filtered_boxes(
            result,
            resized.shape,
            min_box_area_ratio=min_box_area_ratio_override,
        )
        confidences = [b[4] for b in filtered_boxes]

        if scale != 1.0 and filtered_boxes:
            inv = 1.0 / scale
            filtered_boxes = [
                (x1 * inv, y1 * inv, x2 * inv, y2 * inv, conf)
                for (x1, y1, x2, y2, conf) in filtered_boxes
            ]

        count = len(filtered_boxes)
        annotated_frame = self._draw_boxes(frame, filtered_boxes)

        avg_confidence = float(np.mean(confidences)) if confidences else 0.0
        max_confidence = float(np.max(confidences)) if confidences else 0.0
        box_items = [
            {
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "confidence": float(conf_value),
            }
            for (x1, y1, x2, y2, conf_value) in filtered_boxes
        ]
        frame_h, frame_w = frame.shape[:2]

        return annotated_frame, count, {
            "avg_confidence": avg_confidence,
            "max_confidence": max_confidence,
            "detections": count,
            "boxes": box_items,
            "frame_width": int(frame_w),
            "frame_height": int(frame_h),
            "class_filter": "person-only",
            "conf_threshold": conf,
            "iou_threshold": iou,
            "imgsz": imgsz,
            "quality_profile": quality_profile,
            "augment": augment,
            "inference_mode": mode,
            "model_path": model_path,
        }

    def detect_faces_with_stats(
        self,
        frame,
        max_frame_side: int = 1280,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_face_size: int = 24,
        require_face_features: bool = False,
    ):
        if self.face_cascade is None and self.face_profile_cascade is None:
            frame_h, frame_w = frame.shape[:2]
            return frame.copy(), 0, {
                "avg_confidence": 0.0,
                "max_confidence": 0.0,
                "detections": 0,
                "boxes": [],
                "frame_width": int(frame_w),
                "frame_height": int(frame_h),
                "class_filter": "face-only",
                "inference_mode": "face-haar",
                "model_path": "opencv_haarcascade_frontalface_alt2",
            }

        resized, scale = self._resize_if_needed(frame, max_frame_side=max_frame_side)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        detected_boxes = []

        if self.face_cascade is not None:
            frontal = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=(min_face_size, min_face_size),
            )
            for (x, y, w, h) in frontal:
                detected_boxes.append((float(x), float(y), float(x + w), float(y + h)))

        faces = self._nms_face_boxes(detected_boxes, overlap_threshold=0.25)

        inv = (1.0 / scale) if scale != 1.0 else 1.0
        box_items = []
        annotated = frame.copy()

        for (x1_raw, y1_raw, x2_raw, y2_raw) in faces:
            x1 = float(x1_raw) * inv
            y1 = float(y1_raw) * inv
            x2 = float(x2_raw) * inv
            y2 = float(y2_raw) * inv
            if not self._looks_like_face(x1, y1, x2, y2, frame.shape):
                continue
            if require_face_features:
                left = max(0, int(round(x1_raw)))
                top = max(0, int(round(y1_raw)))
                right = min(gray.shape[1], int(round(x2_raw)))
                bottom = min(gray.shape[0], int(round(y2_raw)))
                roi_bgr = resized[top:bottom, left:right] if right > left and bottom > top else None
                has_eye = self._has_face_features(gray, x1_raw, y1_raw, x2_raw, y2_raw)
                has_skin = self._has_skin_tone_presence(roi_bgr)
                if not (has_eye or has_skin):
                    continue
            box_items.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "confidence": None,
                    "label": "face",
                }
            )

            p1 = (int(max(0.0, x1)), int(max(0.0, y1)))
            p2 = (int(max(0.0, x2)), int(max(0.0, y2)))
            cv2.rectangle(annotated, p1, p2, (0, 220, 120), 2)
            cv2.putText(
                annotated,
                "face",
                (p1[0], max(15, p1[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 120),
                1,
            )

        frame_h, frame_w = frame.shape[:2]
        count = len(box_items)
        return annotated, count, {
            "avg_confidence": 1.0 if count > 0 else 0.0,
            "max_confidence": 1.0 if count > 0 else 0.0,
            "detections": count,
            "boxes": box_items,
            "frame_width": int(frame_w),
            "frame_height": int(frame_h),
            "class_filter": "face-only",
            "inference_mode": "face-haar",
            "model_path": "opencv_haarcascade_frontalface_alt2",
            "scale_factor": float(scale_factor),
            "min_neighbors": int(min_neighbors),
            "min_face_size": int(min_face_size),
        }
