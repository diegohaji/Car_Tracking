import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger("car_tracking")


class PipelineReport:
    def __init__(self, video_path: str):
        self.video_path = Path(video_path).name
        self.timestamp = datetime.now().isoformat()
        self.total_frames = 0
        self.processed_frames = 0
        self.fps = 0.0
        self.avg_inference_ms = 0.0
        self.vehicle_counts = []
        self.video_duration_s = 0.0
        self.output_path = ""

    def to_dict(self):
        avg_count = (
            sum(self.vehicle_counts) / len(self.vehicle_counts)
            if self.vehicle_counts
            else 0
        )
        return {
            "video": self.video_path,
            "timestamp": self.timestamp,
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "fps": round(self.fps, 2),
            "avg_inference_ms": round(self.avg_inference_ms, 2),
            "avg_vehicle_count": round(avg_count, 1),
            "max_vehicle_count": max(self.vehicle_counts) if self.vehicle_counts else 0,
            "video_duration_s": round(self.video_duration_s, 2),
            "output_path": str(self.output_path),
        }

    def save(self, output_dir: str) -> Path:
        path = Path(output_dir) / f"{Path(self.video_path).stem}_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Report saved: {path}")
        return path
