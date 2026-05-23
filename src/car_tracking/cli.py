import argparse
import sys
import cv2
from pathlib import Path
from tqdm import tqdm
from .utils.config import load_config
from .utils.logging import setup_logging
from .pipeline.video import VideoReader
from .pipeline.display import show_frame
from .segmentation.model import SegmentationModel
from .segmentation.overlay import apply_mask_overlay, count_vehicles, draw_counter
import time


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Car Tracking — Vehicle Segmentation Pipeline"
    )
    parser.add_argument(
        "--video", "-v", type=str, default="", help="Path to input video file"
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="configs/default.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=1,
        help="Process 1 frame every N",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data/outputs",
        help="Output directory",
    )
    parser.add_argument(
        "--log",
        type=str,
        default="pipeline.log",
        help="Log file path",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    logger = setup_logging(args.log)

    config = load_config(args.config)
    if args.video:
        config.video.path = args.video
    if args.skip:
        config.video.skip = args.skip
    config.output.dir = args.output

    if not config.video.path:
        logger.error("No video path provided. Use --video or set video.path in config.")
        sys.exit(1)

    logger.info(
        f"Starting pipeline — video: {config.video.path}, skip: {config.video.skip}"
    )

    reader = VideoReader(config)

    logger.info("Loading segmentation model...")
    model = SegmentationModel(
        encoder="resnet50",
        input_size=config.model.input_size,
        device=config.model.device,
    )

    pbar = tqdm(total=reader.total_frames, desc="Processing", unit="frame")
    frame_count = 0

    for frame_idx, frame in reader.read():
        if frame is None:
            break
        frame_count += 1

        mask = model.predict(frame)
        overlaid = apply_mask_overlay(frame, mask)
        vehicle_count = count_vehicles(mask)
        display_frame = draw_counter(overlaid, vehicle_count)

        result = show_frame("Car Tracking", display_frame)
        if result == "quit":
            break

        pbar.update(config.video.skip)

    pbar.close()
    reader.release()
    cv2.destroyAllWindows()
    logger.info(
        f"Pipeline complete — processed {frame_count} frames"
    )


if __name__ == "__main__":
    main()
