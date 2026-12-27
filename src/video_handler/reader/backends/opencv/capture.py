import cv2

from ....frame import FrameConverter
from ....metadata import VideoMetadata
from ....types import BGRFrame
from ...frame_timeline import FrameTimeline
from ...frame_timeline_scanner import FrameTimelineScanner
from ...seek_mode import SeekMode
from .options import OpenCVReadOptions

FIRST_SEEK_MARGIN: int = 16
MARGIN_GROWTH: int = 8


class OpenCVCapture:
    """
    `cv2.VideoCapture` that reads frames by index.

    Frames shortly ahead of the current position are reached by decoding through
    the frames in between, which is faster than seeking. OpenCV seeks by the
    average frame rate and does not tell when it misses, so an exact seek checks
    the time of the frame it lands on, and decodes from the start of the video
    where times cannot tell.
    """

    def __init__(
        self,
        video_path: str,
        options: OpenCVReadOptions,
        timeline_scanner: FrameTimelineScanner,
    ) -> None:
        """
        Open the video.

        Parameters
        ----------
        video_path : str
            Path to the video file.
        options : OpenCVReadOptions
            Seek mode and threshold.
        timeline_scanner : FrameTimelineScanner
            Times of the frames, read when an exact seek first needs them.

        Raises
        ------
        ValueError
            If OpenCV cannot open the file.
        """
        self._video_path: str = video_path
        self._options: OpenCVReadOptions = options
        self._timeline_scanner: FrameTimelineScanner = timeline_scanner
        self._capture: cv2.VideoCapture = self._open()
        self._position: int | None = 0

    def _open(self) -> cv2.VideoCapture:
        """
        Open an OpenCV capture at the first frame.

        Returns
        -------
        cv2.VideoCapture
            Opened capture.

        Raises
        ------
        ValueError
            If OpenCV cannot open the file.
        """
        capture = cv2.VideoCapture(self._video_path)
        if not capture.isOpened():
            raise ValueError(f"Failed to open the video file: {self._video_path}")
        return capture

    @property
    def metadata(self) -> VideoMetadata:
        """
        Return the stream properties OpenCV reports.

        Returns
        -------
        VideoMetadata
            Frame count, 0 when the container has none, frame rate and frame size.
        """
        return VideoMetadata(
            frame_count=max(0, int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))),
            fps=float(self._capture.get(cv2.CAP_PROP_FPS)),
            width=int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def read_at(self, frame_index: int) -> BGRFrame | None:
        """
        Decode the frame at `frame_index`.

        Parameters
        ----------
        frame_index : int
            Zero-based frame index.

        Returns
        -------
        BGRFrame | None
            The frame, or None when OpenCV cannot decode it (e.g. past the end).
        """
        if not self.grab_at(frame_index):
            return None
        is_read, frame = self._capture.retrieve()
        return FrameConverter.as_bgr_frame(frame) if is_read else None

    def grab_at(self, frame_index: int) -> bool:
        """
        Move to the frame at `frame_index` without converting it to an array.

        Parameters
        ----------
        frame_index : int
            Zero-based frame index.

        Returns
        -------
        bool
            Whether the video has the frame.
        """
        position = self._position
        if position is not None and 0 <= frame_index - position <= self._options.seek_threshold:
            return self._grab_through(position, frame_index)
        match self._options.seek_mode:
            case SeekMode.APPROXIMATE:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                return self._grab_through(frame_index, frame_index)
            case SeekMode.EXACT:
                return self._grab_exactly(frame_index)

    def _grab_through(self, position: int, frame_index: int) -> bool:
        """
        Grab frames up to and including `frame_index`.

        Parameters
        ----------
        position : int
            Index of the frame the next grab gives.
        frame_index : int
            Target frame index, not before `position`.

        Returns
        -------
        bool
            False when the stream ended first.
        """
        for _ in range(frame_index + 1 - position):
            if not self._capture.grab():
                self._position = None
                return False
        self._position = frame_index + 1
        return True

    def _grab_exactly(self, frame_index: int) -> bool:
        """
        Grab the frame at `frame_index` by a checked seek, else by decoding up to it.

        Parameters
        ----------
        frame_index : int
            Target frame index.

        Returns
        -------
        bool
            Whether the video has the frame.
        """
        # Frames near the start are reached at once, without the scan a seek needs.
        if frame_index > self._options.seek_threshold:
            timeline = self._timeline_scanner.timeline
            if timeline is not None:
                if frame_index >= timeline.frame_count:
                    return False
                if self._seek_and_grab(timeline, frame_index):
                    return True
        if self._position is None or self._position > frame_index:
            self._capture.release()
            self._capture = self._open()
            self._position = 0
        return self._grab_through(self._position, frame_index)

    def _seek_and_grab(self, timeline: FrameTimeline, frame_index: int) -> bool:
        """
        Seek to or before `frame_index`, then grab up to it, checking the times.

        Parameters
        ----------
        timeline : FrameTimeline
            Times of the frames.
        frame_index : int
            Target frame index.

        Returns
        -------
        bool
            False when no seek led to the frame.
        """
        seconds = float(timeline.milliseconds[frame_index] - timeline.milliseconds[0]) / 1000
        # The index OpenCV takes for this time, which differs when the frame rate varies.
        requested = round(seconds * float(self._capture.get(cv2.CAP_PROP_FPS)))
        margin = 0
        while True:
            start = max(0, requested - margin)
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, start)
            landed = self._grabbed_index(timeline) if self._capture.grab() else None
            if landed is not None and landed <= frame_index:
                is_reached = (
                    self._grab_through(landed + 1, frame_index)
                    and self._grabbed_index(timeline) == frame_index
                )
                if is_reached:
                    return True
            if start == 0:
                self._position = None
                return False
            margin = max(FIRST_SEEK_MARGIN, margin * MARGIN_GROWTH)

    def _grabbed_index(self, timeline: FrameTimeline) -> int | None:
        """
        Return which frame was grabbed last, by its time.

        Parameters
        ----------
        timeline : FrameTimeline
            Times of the frames.

        Returns
        -------
        int | None
            Frame index, or None when no frame has that time.
        """
        return timeline.index_at(float(self._capture.get(cv2.CAP_PROP_POS_MSEC)))

    def release(self) -> None:
        """Release the underlying capture."""
        self._capture.release()
