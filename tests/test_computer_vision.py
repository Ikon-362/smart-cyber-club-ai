from types import SimpleNamespace

import numpy as np
import pytest

from computer_vision.analyzer import analyze_test_video


class FakeCapture:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, property_code):
        return {1: 1, 2: len(self.frames)}[property_code]

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self):
        self.released = True


class FakeHogDetector:
    def setSVMDetector(self, detector):
        self.detector = detector

    def detectMultiScale(self, frame, **_kwargs):
        if frame.mean() > 100:
            return [(0, 0, 4, 4)], [0.8]
        return [], []


def make_fake_cv2(frames):
    capture = FakeCapture(frames)
    cv2_module = SimpleNamespace(
        CAP_PROP_FPS=1,
        CAP_PROP_FRAME_COUNT=2,
        COLOR_BGR2GRAY=3,
        VideoCapture=lambda _path: capture,
        HOGDescriptor=FakeHogDetector,
        HOGDescriptor_getDefaultPeopleDetector=lambda: "default-detector",
        cvtColor=lambda frame, _code: frame.mean(axis=2).astype(np.uint8),
        absdiff=lambda left, right: np.abs(left.astype(np.int16) - right.astype(np.int16)).astype(np.uint8),
        resize=lambda frame, _size: frame,
    )
    return cv2_module, capture


def test_video_analysis_samples_at_interval_and_reports_person_detections(tmp_path) -> None:
    frames = [
        np.full((128, 64, 3), value, dtype=np.uint8)
        for value in (0, 30, 60, 130, 220)
    ]
    cv2_module, capture = make_fake_cv2(frames)

    result = analyze_test_video(
        tmp_path / "test.mp4",
        station_code="PC-01",
        sample_interval_seconds=2,
        cv2_module=cv2_module,
    )

    assert result["sampled_frames"] == 3
    assert [row["video_time_seconds"] for row in result["observations"]] == [0, 2, 4]
    assert [row["person_detected"] for row in result["observations"]] == [False, False, True]
    assert result["occupancy_labels_inferred"] is False
    assert capture.released


def test_video_analysis_skips_person_detector_for_small_frames(tmp_path) -> None:
    frames = [np.full((8, 8, 3), 220, dtype=np.uint8)]
    cv2_module, _capture = make_fake_cv2(frames)

    result = analyze_test_video(tmp_path / "small.mp4", station_code="PC-01", cv2_module=cv2_module)

    observation = result["observations"][0]
    assert observation["person_count"] == 0
    assert observation["detector_skipped_small_frame"] is True


def test_video_analysis_rejects_video_without_frames(tmp_path) -> None:
    cv2_module, capture = make_fake_cv2([])

    with pytest.raises(ValueError, match="no decodable frames"):
        analyze_test_video(tmp_path / "empty.mp4", station_code="PC-01", cv2_module=cv2_module)

    assert capture.released
