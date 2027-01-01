import cv2
import numpy as np

from ....types import BGRFrame

LABEL_ORIGIN: tuple[int, int] = (30, 40)
LABEL_FONT_SCALE: float = 0.6
LABEL_THICKNESS: int = 2
# Rows from the top of the frame the label can reach, so that only they are processed.
LABEL_STRIP_HEIGHT: int = 60


class FrameLabelDrawer:
    """
    Draw an incrementing ``Frame: {n}`` label onto consecutive frames.

    The label is white with a black outline, readable on bright and dark frames. The
    outline is grown from the drawn text itself: a thicker black text below it, the usual
    way, does not show in OpenCV 5, which draws both about equally thick.
    """

    def __init__(self, start: int, step: int) -> None:
        """
        Initialize the counter.

        Parameters
        ----------
        start : int
            Number drawn on the first frame.
        step : int
            Increment per frame.
        """
        self._next_number: int = start
        self._step: int = step

    def draw(self, frame: BGRFrame) -> BGRFrame:
        """
        Return a labeled copy of `frame` and advance the counter.

        Parameters
        ----------
        frame : BGRFrame
            Frame to label; left unmodified.

        Returns
        -------
        BGRFrame
            Labeled copy.
        """
        labeled_frame = frame.copy()
        text = f"Frame: {self._next_number}"
        strip = labeled_frame[:LABEL_STRIP_HEIGHT]
        mask = np.zeros(strip.shape[:2], dtype=np.uint8)
        cv2.putText(
            mask,
            text,
            LABEL_ORIGIN,
            cv2.FONT_HERSHEY_SIMPLEX,
            LABEL_FONT_SCALE,
            255,
            LABEL_THICKNESS,
        )
        strip[cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8)) > 0] = 0
        strip[mask > 0] = 255
        self._next_number += self._step
        return labeled_frame
