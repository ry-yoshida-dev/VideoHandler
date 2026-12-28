from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
from numpy.typing import NDArray

from ..metadata import VideoMetadata
from .frame_source import FrameSource
from .frame_timeline_scanner import FrameTimelineScanner
from .parameters import VideoReadParameters


class BaseVideoReader[FrameT](ABC):
    """
    Iteration, prefetching and lifetime shared by the readers of every backend.

    Implements `VideoFrameReader`. A backend supplies the metadata, a
    `FrameSource` for iteration and a decoder for random access, which are
    independent, so random access never disturbs iteration.

    Attributes
    ----------
    video_path : str
        Path to the video file.
    parameters : VideoReadParameters
        Frames yielded by iteration.
    """

    def __init__(self, video_path: str, parameters: VideoReadParameters) -> None:
        """
        Check the file and start before its first frame.

        Parameters
        ----------
        video_path : str
            Path to the video file.
        parameters : VideoReadParameters
            Frames yielded by iteration.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        if not Path(video_path).is_file():
            raise FileNotFoundError(f"The video file does not exist: {video_path}")
        self.video_path: str = video_path
        self.parameters: VideoReadParameters = parameters
        self._timeline_scanner: FrameTimelineScanner = FrameTimelineScanner(video_path)
        self._source: FrameSource[FrameT] | None = None
        self._last_frame_index: int | None = None
        self._is_released: bool = False

    @property
    @abstractmethod
    def metadata(self) -> VideoMetadata:
        """
        Return the stream properties of the video.

        Returns
        -------
        VideoMetadata
            Frame count, frame rate and frame size.
        """

    @abstractmethod
    def _open_source(self) -> FrameSource[FrameT]:
        """
        Open the source iteration reads from.

        Returns
        -------
        FrameSource[FrameT]
            Source positioned at `parameters.start_frame`.
        """

    @abstractmethod
    def _decode_frame_at(self, frame_index: int) -> FrameT:
        """
        Decode one frame for random access.

        Parameters
        ----------
        frame_index : int
            Zero-based frame index, not negative.

        Returns
        -------
        FrameT
            The frame.

        Raises
        ------
        IndexError
            If the index lies outside the video.
        """

    @abstractmethod
    def _release_random_access(self) -> None:
        """Release what `_decode_frame_at` uses."""

    @property
    def is_exhausted(self) -> bool:
        """
        Return whether iteration has no frame left to yield.

        Returns
        -------
        bool
            True once the end of the range is reached or decoding has ended.
        """
        if self._source is None:
            return not self.parameters.is_within_range(
                self.parameters.start_frame, self.metadata.frame_count
            )
        return self._source.is_exhausted

    @property
    def last_frame_index(self) -> int | None:
        """
        Return the index of the frame most recently yielded or skipped.

        Returns
        -------
        int | None
            Frame index, or None before the first step.
        """
        return self._last_frame_index

    def _require_open(self) -> None:
        """
        Check that the reader still holds its resources.

        Raises
        ------
        RuntimeError
            If the reader has been released.
        """
        if self._is_released:
            raise RuntimeError(f"The reader has already been released: {self.video_path}")

    def _require_source(self) -> FrameSource[FrameT]:
        """
        Return the iteration source, opening it on first use.

        Returns
        -------
        FrameSource[FrameT]
            The source.
        """
        self._require_open()
        if self._source is None:
            self._source = self._open_source()
        return self._source

    def __iter__(self) -> Self:
        """
        Return the reader itself.

        Returns
        -------
        Self
            This reader.
        """
        return self

    def __next__(self) -> FrameT:
        """
        Return the next frame and advance by `frame_step`.

        Returns
        -------
        FrameT
            The next frame.

        Raises
        ------
        StopIteration
            If no frame is left.
        RuntimeError
            If the reader has been released.
        """
        item = self._require_source().next_frame()
        if item is None:
            raise StopIteration
        self._last_frame_index = item.frame_index
        return item.frame

    def __len__(self) -> int:
        """
        Return the frame count of the whole video.

        Returns
        -------
        int
            Frame count of `metadata`.
        """
        return self.metadata.frame_count

    def skip(self) -> None:
        """
        Advance past the next frame, without decoding it unless prefetching.

        Raises
        ------
        StopIteration
            If no frame is left.
        RuntimeError
            If the reader has been released.
        """
        skipped_frame_index = self._require_source().skip_frame()
        if skipped_frame_index is None:
            raise StopIteration
        self._last_frame_index = skipped_frame_index

    def reset(self) -> None:
        """Rewind iteration to `start_frame`."""
        if self._source is not None:
            self._source.release()
            self._source = None
        self._last_frame_index = None

    def read_frame_at(self, frame_index: int) -> FrameT:
        """
        Return the frame at an arbitrary index without advancing iteration.

        Parameters
        ----------
        frame_index : int
            Zero-based frame index.

        Returns
        -------
        FrameT
            The frame at `frame_index`.

        Raises
        ------
        IndexError
            If the index lies outside the video.
        RuntimeError
            If the reader has been released.
        """
        self._require_open()
        if frame_index < 0:
            raise IndexError(f"frame_index must be non-negative, got {frame_index}")
        return self._decode_frame_at(frame_index)

    def read_frame_seconds(self) -> NDArray[np.float64] | None:
        """
        Return when each frame is shown, without decoding the video.

        The file is scanned on the first call, and the times are kept for the next ones.

        Returns
        -------
        NDArray[np.float64] | None
            Seconds from the first frame, by frame index and strictly ascending, or None
            when the file does not tell them. Where the frame rate is constant, they can
            run past the last frame.

        Raises
        ------
        RuntimeError
            If the reader has been released.
        """
        self._require_open()
        timeline = self._timeline_scanner.timeline
        return None if timeline is None else timeline.seconds

    def release(self) -> None:
        """Stop prefetching and release every decoder. Calling it again has no effect."""
        self.reset()
        if not self._is_released:
            self._is_released = True
            self._release_random_access()

    def __enter__(self) -> Self:
        """
        Enter a context that releases the reader on exit.

        Returns
        -------
        Self
            This reader.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the reader."""
        self.release()

    def __str__(self) -> str:
        """
        Describe the reader by its file and stream.

        Returns
        -------
        str
            Class name, path and metadata.
        """
        return f"{type(self).__name__}(video_path={self.video_path}, metadata={self.metadata})"
