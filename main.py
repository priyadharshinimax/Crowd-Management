import argparse
import time

import cv2

from analysis import CrowdAnalyzer
from database import SessionLocal, create_record, verify_database
from detection import CrowdDetector


def parse_source(source: str):
	"""Convert numeric webcam source to int, keep file/stream sources as string."""
	return int(source) if source.isdigit() else source


def draw_overlay(frame, count: int, density: str, prediction: str, alert: str | None, confidence: float = 0.0):
	color = (0, 255, 0)
	if density == "MEDIUM":
		color = (0, 255, 255)
	elif density == "HIGH":
		color = (0, 0, 255)

	cv2.putText(frame, f"Count: {count}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
	cv2.putText(frame, f"Density: {density}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
	cv2.putText(frame, f"Trend: {prediction}", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
	cv2.putText(frame, f"Confidence: {confidence:.2f}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

	if alert:
		cv2.putText(frame, alert, (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


def save_record(db, count: int, density: str, prediction: str, alert: str | None, confidence: float | None = None):
	"""Save detection record to database."""
	try:
		create_record(db, count=count, density=density, prediction=prediction, alert=alert, confidence=confidence)
	except Exception as e:
		print(f"⚠ Error saving record: {e}")


def run_app(source, model_path: str | None, history_size: int, save_interval: float):
	detector = CrowdDetector(model_path=model_path)
	analyzer = CrowdAnalyzer(history_size=history_size)

	cap = cv2.VideoCapture(source)
	if not cap.isOpened():
		raise RuntimeError(f"Could not open video source: {source}")

	db = SessionLocal()
	last_save = 0.0

	print(f"✓ Starting crowd detection from source: {source}")
	print(f"✓ Saving records every {save_interval} seconds")
	
	try:
		while True:
			ok, frame = cap.read()
			if not ok:
				break

			annotated_frame, count, stats = detector.process_frame_with_stats(
				frame,
				max_frame_side=1600,
				quality_profile="accurate",
			)
			analyzer.update_history(count)

			density = analyzer.get_density(count)
			prediction = analyzer.get_prediction()
			alert = analyzer.check_alert(density, count=count, prediction=prediction)
			avg_confidence = stats.get("avg_confidence", 0.0)

			draw_overlay(annotated_frame, count, density, prediction, alert, avg_confidence)

			now = time.time()
			if now - last_save >= save_interval:
				save_record(db, count, density, prediction, alert, avg_confidence)
				last_save = now

			cv2.imshow("Crowd Management", annotated_frame)
			key = cv2.waitKey(1) & 0xFF
			if key in (ord("q"), 27):  # q or ESC
				break
	finally:
		cap.release()
		cv2.destroyAllWindows()
		db.close()
		print("✓ Detection stopped")


def main():
	# Verify database first
	if not verify_database():
		print("⚠ Database verification failed, but continuing...")
	
	parser = argparse.ArgumentParser(description="Real-time crowd monitoring with YOLOv8")
	parser.add_argument("--source", default="0", help="Webcam index (e.g. 0) or video file path")
	parser.add_argument("--model", default=None, help="YOLO model path (defaults to best.pt if available, otherwise yolov8s.pt)")
	parser.add_argument("--history-size", type=int, default=10, help="History window for trend prediction")
	parser.add_argument("--save-interval", type=float, default=2.0, help="Seconds between DB inserts")
	args = parser.parse_args()

	run_app(
		source=parse_source(args.source),
		model_path=args.model,
		history_size=args.history_size,
		save_interval=args.save_interval,
	)


if __name__ == "__main__":
	main()




