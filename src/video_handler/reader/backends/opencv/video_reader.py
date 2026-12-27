from __future__ import annotations

from typing import override

from ....metadata import VideoMetadata
from ....types import BGRFrame
from ...frame_source import FrameSource
from ...parameters import VideoReadParameters
from ...prefetch import PrefetchBuffer
from ...video_reader import BaseVideoReader
from .capture import OpenCVCapture
from .cursor import OpenCVFrameCursor
from .frame_timeline_scanner import FrameTimelineScanner
from .options import OpenCVReadOptions


class OpenCVVideoReader(BaseVideoReader[BGRFrame]):
    """
    Read `BGRFrame` frames from a video file with OpenCV.

    OpenCV's frame count comes from the container and can be inaccurate, so
    iteration also stops when a read fails.

    Attributes
    ----------
    options : OpenCVReadOptions
        Seek and prefetch settings.
    """

    def __init__(
        self,
        video_path: str,
        parameters: VideoReadParameters = VideoReadParameters(),
        options: OpenCVReadOptions = OpenCVReadOptions(),
    ) -> None:
        """
        Open the video.

        Parameters
        ----------
        video_path : str
            Path to the video file.
        parameters : VideoReadParameters, optional
            Frames yielded by iteration, by default every frame.
        options : OpenCVReadOptions, optional
            Seek and prefetch settings.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        ValueError
            If OpenCV cannot open the file.
        """
        super().__init__(video_path, parameters)
        self.options: OpenCVReadOptions = options
        self._timeline_scanner: FrameTimelineScanner = FrameTimelineScanner(video_path)
        self._random_access_capture: OpenCVCapture = self._open_capture()
        self._metadata: VideoMetadata = self._random_access_capture.metadata

    @property
    @override
    def metadata(self) -> VideoMetadata:
        """
        Return the stream properties of the video.

        Returns
        -------
        VideoMetadata
            Frame count, frame rate and frame size.
        """
        return self._metadata

    def _open_capture(self) -> OpenCVCapture:
        """
        Open a capture of the video.

        Returns
        -------
        OpenCVCapture
            Capture sharing the scanned timeline with the others of this reader.
        """
        return OpenCVCapture(self.video_path, self.options, self._timeline_scanner)

    @override
    def _open_source(self) -> FrameSource[BGRFrame]:
        cursor = OpenCVFrameCursor(
            capture=self._open_capture(),
            parameters=self.parameters,
            frame_count=self._metadata.frame_count,
        )
        if self.options.is_prefetch_enabled:
            return PrefetchBuffer(cursor, self.options.prefetch_queue_size)
        return cursor

    @override
    def _decode_frame_at(self, frame_index: int) -> BGRFrame:
        frame = self._random_access_capture.read_at(frame_index)
        if frame is None:
            raise IndexError(f"Failed to read frame {frame_index} from {self.video_path}")
        return frame

    @override
    def _release_random_access(self) -> None:
        self._random_access_capture.release()
