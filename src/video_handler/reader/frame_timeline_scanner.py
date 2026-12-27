from functools import cached_property

import cv2
import numpy as np

from .frame_timeline import FrameTimeline

RAW_PACKET_FORMAT: int = -1
FIRST_END_MARGIN: int = 2
MARGIN_GROWTH: int = 8


class FrameTimelineScanner:
    """
    Read the time of every frame from the packets of a video, without decoding them.

    A container can hold packets that no frame is shown for, such as the start of
    a trimmed video, so the times are compared with decoded frames before use.
    """

    def __init__(self, video_path: str) -> None:
        """
        Remember the video; it is not opened until `timeline` is read.

        Parameters
        ----------
        video_path : str
            Path to the video file.
        """
        self._video_path: str = video_path

    @cached_property
    def timeline(self) -> FrameTimeline | None:
        """
        Return the times of the frames, scanning the file on first use.

        Returns
        -------
        FrameTimeline | None
            The timeline, or None when the packets have no times that match the
            decoded frames.
        """
        milliseconds = np.sort(np.array(self._packet_milliseconds(), dtype=np.float64))
        if not FrameTimeline.is_ascending(milliseconds):
            return None
        timeline = FrameTimeline(milliseconds)
        capture = cv2.VideoCapture(self._video_path)
        try:
            if not capture.grab() or timeline.index_at(self._millisecond_of(capture)) != 0:
                return None
            # Packets without a frame shift later indices, unless every gap is the same.
            if timeline.is_uniform:
                return timeline
            last_millisecond = self._last_millisecond(capture, timeline.frame_count)
        finally:
            capture.release()
        if last_millisecond is None:
            return None
        is_whole = timeline.index_at(last_millisecond) == timeline.frame_count - 1
        return timeline if is_whole else None

    def _packet_milliseconds(self) -> list[float]:
        """
        Read the time of every packet.

        Returns
        -------
        list[float]
            Times in decoding order; empty when OpenCV cannot read packets.
        """
        capture = cv2.VideoCapture(
            self._video_path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_FORMAT, RAW_PACKET_FORMAT]
        )
        try:
            milliseconds: list[float] = []
            while capture.grab():
                milliseconds.append(self._millisecond_of(capture))
            return milliseconds
        finally:
            capture.release()

    @staticmethod
    def _millisecond_of(capture: cv2.VideoCapture) -> float:
        """
        Return the time of the frame or packet grabbed last.

        Parameters
        ----------
        capture : cv2.VideoCapture
            Capture that has grabbed one.

        Returns
        -------
        float
            Time in milliseconds.
        """
        return float(capture.get(cv2.CAP_PROP_POS_MSEC))

    @classmethod
    def _last_millisecond(cls, capture: cv2.VideoCapture, frame_count: int) -> float | None:
        """
        Decode the end of the video and return the time of its last frame.

        Parameters
        ----------
        capture : cv2.VideoCapture
            Capture to seek in.
        frame_count : int
            Number of packets.

        Returns
        -------
        float | None
            Time in milliseconds, or None when no frame can be decoded.
        """
        margin = FIRST_END_MARGIN
        while True:
            start = max(0, frame_count - margin)
            capture.set(cv2.CAP_PROP_POS_FRAMES, start)
            last_millisecond: float | None = None
            while capture.grab():
                last_millisecond = cls._millisecond_of(capture)
            if last_millisecond is not None or start == 0:
                return last_millisecond
            margin *= MARGIN_GROWTH
