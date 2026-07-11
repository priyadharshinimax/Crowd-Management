from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib import parse, request


def post_file_json(url: str, field_name: str, file_path: Path, content_type: str) -> dict:
    boundary = "----CrowdMgmtBoundary"
    payload_start = (
        f"--{boundary}\r\n"
        f"Content-Disposition: form-data; name=\"{field_name}\"; filename=\"{file_path.name}\"\r\n"
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8")
    payload_end = f"\r\n--{boundary}--\r\n".encode("utf-8")
    file_bytes = file_path.read_bytes()
    body = payload_start + file_bytes + payload_end

    req = request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    req.add_header("Content-Length", str(len(body)))

    with request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quick accuracy smoke tests against backend API")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000", help="Backend API base URL")
    parser.add_argument("--image", default="test_upload.jpg", help="Path to a test image")
    parser.add_argument("--video", default=None, help="Optional path to a test video")
    args = parser.parse_args()

    api_base = args.api_base.rstrip("/")
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_query = parse.urlencode(
        {
            "persist": "false",
            "quality_profile": "accurate",
            "max_frame_side": "1920",
            "source_key": "smoke-image",
        }
    )
    image_url = f"{api_base}/analyze-image?{image_query}"
    image_result = post_file_json(image_url, "image", image_path, "image/jpeg")

    print("Image test:")
    print(
        json.dumps(
            {
                "count": image_result.get("count"),
                "density": image_result.get("density"),
                "prediction": image_result.get("prediction"),
                "avg_confidence": (image_result.get("confidence") or {}).get("avg_confidence"),
                "detections": (image_result.get("confidence") or {}).get("detections"),
            },
            indent=2,
        )
    )

    if args.video:
        video_path = Path(args.video)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        video_query = parse.urlencode(
            {
                "persist": "false",
                "quality_profile": "accurate",
                "max_frame_side": "1440",
                "sample_every_n_frames": "15",
                "source_key": "smoke-video",
            }
        )
        video_url = f"{api_base}/analyze-video?{video_query}"
        video_result = post_file_json(video_url, "video", video_path, "video/mp4")

        print("Video test:")
        print(
            json.dumps(
                {
                    "avg_count": (video_result.get("summary") or {}).get("avg_count"),
                    "max_count": (video_result.get("summary") or {}).get("max_count"),
                    "last_prediction": (video_result.get("summary") or {}).get("last_prediction"),
                    "sampled_frames": (video_result.get("video") or {}).get("sampled_frames"),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()