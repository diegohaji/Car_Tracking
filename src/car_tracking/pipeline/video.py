import cv2
import logging
from pathlib import Path
from ..utils.config import AppConfig

logger = logging.getLogger("car_tracking")


class VideoReader:
    def __init__(self, config: AppConfig):
        self.path = Path(config.video.path)
        self.skip = config.video.skip
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {self.path}")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_idx = 0
        logger.info(
            f"Opened {self.path.name}: {self.total_frames} frames @ {self.fps:.2f} FPS"
        )

    def read(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                return
            self.frame_idx += 1
            if (self.frame_idx - 1) % self.skip == 0:
                yield self.frame_idx, frame

    def release(self):
        self.cap.release()
        logger.info("VideoReader released")
