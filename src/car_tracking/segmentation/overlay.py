import cv2
import numpy as np

CAR_COLOR = (0, 255, 0)


def apply_mask_overlay(
    frame: np.ndarray, mask: np.ndarray, alpha: float = 0.4
) -> np.ndarray:
    overlay = frame.copy()
    binary = (mask > 0.5).astype(np.uint8) * 255

    colored_mask = np.zeros_like(frame)
    colored_mask[binary > 0] = CAR_COLOR

    result = cv2.addWeighted(overlay, 1.0, colored_mask, alpha, 0)
    return result


def count_vehicles(mask: np.ndarray, min_area: int = 500) -> int:
    binary = (mask > 0.5).astype(np.uint8) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    vehicle_count = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            vehicle_count += 1
    return vehicle_count


def draw_counter(frame: np.ndarray, count: int) -> np.ndarray:
    result = frame.copy()
    text = f"Vehicles: {count}"

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    bx, by, bw, bh = 10, 10, tw + 20, th + 20

    sub = result[by : by + bh, bx : bx + bw]
    overlay_bg = np.full_like(sub, (0, 0, 0), dtype=np.uint8)
    blended = cv2.addWeighted(sub, 0.6, overlay_bg, 0.4, 0)
    result[by : by + bh, bx : bx + bw] = blended

    cv2.putText(
        result,
        text,
        (bx + 10, by + th + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
    )
    return result
