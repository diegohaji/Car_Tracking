import cv2
import logging
from pathlib import Path

logger = logging.getLogger("car_tracking")

FOURCC_MAP = {
    "mp4": cv2.VideoWriter_fourcc(*"mp4v"),
    "avi": cv2.VideoWriter_fourcc(*"XVID"),
    "mov": cv2.VideoWriter_fourcc(*"mp4v"),
}


class VideoWriter:
    def __init__(
        self,
        output_dir: str,
        filename: str,
        fps: float,
        frame_size,
        fmt: str = "mp4",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.filename = f"{Path(filename).stem}_processed.{fmt}"
        self.path = self.output_dir / self.filename

        fourcc = FOURCC_MAP.get(fmt, FOURCC_MAP["mp4"])
        self.writer = cv2.VideoWriter(str(self.path), fourcc, fps, frame_size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to create VideoWriter: {self.path}")
        logger.info(f"VideoWriter opened: {self.path}")

    def write(self, frame):
        self.writer.write(frame)

    def release(self):
        self.writer.release()
        logger.info(f"VideoWriter saved: {self.path}")
        return self.path
