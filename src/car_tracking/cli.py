import argparse
import sys
import cv2
import time
from pathlib import Path
from tqdm import tqdm
from .utils.config import load_config
from .utils.logging import setup_logging
from .utils.report import PipelineReport
from .pipeline.video import VideoReader
from .pipeline.display import show_frame
from .pipeline.writer import VideoWriter
from .segmentation.model import SegmentationModel
from .segmentation.overlay import apply_mask_overlay, count_vehicles, draw_counter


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

    _, first_frame = next(reader.read())
    reader.release()

    h, w = first_frame.shape[:2]
    reader = VideoReader(config)

    writer = VideoWriter(
        output_dir=config.output.dir,
        filename=Path(config.video.path).name,
        fps=reader.fps / config.video.skip,
        frame_size=(w, h),
    )
    report = PipelineReport(config.video.path)
    report.total_frames = reader.total_frames

    pbar = tqdm(total=reader.total_frames, desc="Processing", unit="frame")
    inference_times = []

    for frame_idx, frame in reader.read():
        if frame is None:
            break

        t0 = time.perf_counter()
        mask = model.predict(frame)
        inference_times.append((time.perf_counter() - t0) * 1000)

        overlaid = apply_mask_overlay(frame, mask)
        vehicle_count = count_vehicles(mask)
        report.vehicle_counts.append(vehicle_count)
        display_frame = draw_counter(overlaid, vehicle_count)

        writer.write(display_frame)
        result = show_frame("Car Tracking", display_frame)
        if result == "quit":
            break

        pbar.update(config.video.skip)

    pbar.close()
    reader.release()
    writer.release()
    output_path = writer.path

    report.processed_frames = len(report.vehicle_counts)
    report.avg_inference_ms = (
        sum(inference_times) / len(inference_times) if inference_times else 0
    )
    report.fps = (
        report.processed_frames / (sum(inference_times) / 1000)
        if inference_times
        else 0
    )
    report.video_duration_s = reader.total_frames / reader.fps if reader.fps else 0
    report.output_path = str(output_path)
    report.save(config.output.dir)

    cv2.destroyAllWindows()
    logger.info(
        f"Pipeline complete — {report.processed_frames} frames, "
        f"avg {report.avg_inference_ms:.1f}ms/frame"
    )
    print(f"\n  Output: {output_path}")
    print(
        f"  Report: {Path(config.output.dir) / f'{Path(config.video.path).stem}_report.json'}"
    )


if __name__ == "__main__":
    main()
