"""Bounded OpenCV analysis for short, user-supplied test videos."""

from pathlib import Path
from typing import Any


MAX_SAMPLED_FRAMES = 300
MAX_FRAME_WIDTH = 640


def analyze_test_video(
    video_path: str | Path,
    *,
    station_code: str,
    sample_interval_seconds: float = 2.0,
    cv2_module: Any | None = None,
) -> dict[str, object]:
    """Sample frames and run OpenCV's baseline HOG pedestrian detector.

    Person detections are useful for checking video quality and camera framing.
    They are not validated per-PC occupancy labels, especially for seated players.
    """
    if sample_interval_seconds <= 0:
        raise ValueError("Sample interval must be greater than zero.")
    station_code = station_code.strip()
    if not station_code:
        raise ValueError("Station code cannot be empty.")

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as error:
            raise ImportError("Install opencv-python-headless to analyze test videos.") from error

    capture = cv2_module.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError("Unable to open video file.")

        raw_fps = float(capture.get(cv2_module.CAP_PROP_FPS) or 0)
        fps = raw_fps if raw_fps > 0 else None
        frame_count = max(0, int(capture.get(cv2_module.CAP_PROP_FRAME_COUNT) or 0))
        effective_fps = fps or 30.0
        frame_interval = max(1, round(effective_fps * sample_interval_seconds))

        detector = cv2_module.HOGDescriptor()
        detector.setSVMDetector(cv2_module.HOGDescriptor_getDefaultPeopleDetector())

        observations: list[dict[str, object]] = []
        previous_gray = None
        frame_index = 0
        small_frames_skipped = 0
        while len(observations) < MAX_SAMPLED_FRAMES:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % frame_interval == 0:
                height, width = frame.shape[:2]
                if width > MAX_FRAME_WIDTH:
                    resized_height = max(1, round(height * MAX_FRAME_WIDTH / width))
                    frame = cv2_module.resize(frame, (MAX_FRAME_WIDTH, resized_height))

                gray = cv2_module.cvtColor(frame, cv2_module.COLOR_BGR2GRAY)
                motion_score = 0.0
                if previous_gray is not None:
                    difference = cv2_module.absdiff(gray, previous_gray)
                    motion_score = float(difference.mean()) / 255.0
                previous_gray = gray

                detector_skipped = gray.shape[1] < 64 or gray.shape[0] < 128
                if detector_skipped:
                    rectangles = []
                    small_frames_skipped += 1
                else:
                    rectangles, _weights = detector.detectMultiScale(
                        frame,
                        winStride=(8, 8),
                        padding=(8, 8),
                        scale=1.05,
                    )
                person_count = len(rectangles)
                observations.append(
                    {
                        "station_code": station_code,
                        "video_time_seconds": round(frame_index / fps, 2) if fps else None,
                        "person_count": person_count,
                        "person_detected": person_count > 0,
                        "detector_skipped_small_frame": detector_skipped,
                        "mean_brightness": round(float(gray.mean()), 2),
                        "motion_score": round(motion_score, 4),
                    }
                )
            frame_index += 1

        if frame_index == 0:
            raise ValueError("Video contains no decodable frames.")

        duration_seconds = round(frame_count / fps, 2) if fps and frame_count else None
        return {
            "analysis": "test_video_hog_sampling",
            "detector": "opencv_hog_people_detector",
            "station_code": station_code,
            "fps": round(fps, 3) if fps else None,
            "duration_seconds": duration_seconds,
            "frame_count": frame_count,
            "sample_interval_seconds": sample_interval_seconds,
            "sampled_frames": len(observations),
            "sampling_truncated": frame_index < frame_count,
            "person_detections": sum(int(item["person_count"]) for item in observations),
            "peak_people_in_frame": max(int(item["person_count"]) for item in observations),
            "occupancy_labels_inferred": False,
            "observations": observations,
            "warnings": ([
                "The default HOG detector is a baseline and may miss seated players.",
                "Person detections are not validated per-station occupancy labels.",
            ] + (["Frames smaller than 64x128 pixels were sampled but skipped by the person detector."] if small_frames_skipped else [])),
        }
    finally:
        capture.release()
