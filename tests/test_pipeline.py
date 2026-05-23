import pytest
import numpy as np
import cv2
from pathlib import Path


class TestVideoReader:
    def test_config_loading(self):
        from car_tracking.utils.config import load_config

        cfg = load_config("configs/default.yaml")
        assert cfg.video.skip == 1
        assert "car" in cfg.model.classes

    def test_report_generation(self):
        from car_tracking.utils.report import PipelineReport

        r = PipelineReport("test.mp4")
        r.processed_frames = 50
        r.vehicle_counts = [3, 5, 7, 2]
        d = r.to_dict()
        assert d["processed_frames"] == 50
        assert d["avg_vehicle_count"] == 4.25

    def test_count_vehicles_empty(self):
        from car_tracking.segmentation.overlay import count_vehicles

        mask = np.zeros((100, 100), dtype=np.float32)
        assert count_vehicles(mask, min_area=10) == 0

    def test_count_vehicles_one(self):
        from car_tracking.segmentation.overlay import count_vehicles

        mask = np.zeros((100, 100), dtype=np.float32)
        mask[20:40, 20:40] = 1.0
        assert count_vehicles(mask, min_area=10) == 1

    def test_mask_overlay_shape(self):
        from car_tracking.segmentation.overlay import apply_mask_overlay

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        mask = np.random.rand(100, 100).astype(np.float32)
        result = apply_mask_overlay(frame, mask)
        assert result.shape == frame.shape

    def test_counter_styled(self):
        from car_tracking.segmentation.overlay import draw_counter

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = draw_counter(frame, 5)
        assert result.shape == frame.shape

    def test_videowriter_write(self):
        from car_tracking.pipeline.writer import VideoWriter

        w = VideoWriter("data/outputs", "test.mp4", 30, (640, 480))
        w.write(np.zeros((480, 640, 3), dtype=np.uint8))
        p = w.release()
        assert p.exists()

    def test_videoreader_import(self):
        from car_tracking.pipeline.video import VideoReader

        assert VideoReader is not None
