import cv2

PAUSED = False


def show_frame(title: str, frame) -> str:
    global PAUSED
    cv2.imshow(title, frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        PAUSED = not PAUSED
        while PAUSED:
            key2 = cv2.waitKey(100) & 0xFF
            if key2 != 255:
                PAUSED = False
    elif key == ord("q") or key == 27:
        return "quit"
    return "continue"
