from collections.abc import Iterator
from types import TracebackType
from typing import Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..metadata import VideoMetadata


@runtime_checkable
class VideoFrameReader[FrameT](Protocol):
    """
    Sequential and random-access frame reading from one video file.

    Every backend implements this surface, so backend-agnostic code never
    depends on which one is behind it. A reader is a single-pass iterator
    over the frames selected by its `VideoReadParameters`; call `reset` to
    iterate again. Random access through `read_frame_at` never disturbs the
    iteration position.
    """

    @property
    def metadata(self) -> VideoMetadata:
        """
        Return the stream properties of the video.

        Returns
        -------
        VideoMetadata
            Frame count, frame rate and frame size.
        """
        ...

    @property
    def is_exhausted(self) -> bool:
        """
        Return whether iteration has no frame left to yield.

        Returns
        -------
        bool
            True once the end of the range is reached or decoding has ended. While
            it is False, `__next__` can still raise `StopIteration` when the video
            holds fewer frames than its container reports.
        """
        ...

    @property
    def last_frame_index(self) -> int | None:
        """
        Return the index of the frame most recently yielded or skipped.

        Returns
        -------
        int | None
            Frame index, or None before the first step.
        """
        ...

    def __iter__(self) -> Iterator[FrameT]:
        """
        Return the reader itself.

        Returns
        -------
        Iterator[FrameT]
            This reader.
        """
        ...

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
        """
        ...

    def __len__(self) -> int:
        """
        Return the frame count of the whole video.

        Returns
        -------
        int
            Frame count of `metadata`.
        """
        ...

    def skip(self) -> None:
        """
        Advance past the next frame, decoding it only if that cannot be avoided.

        Raises
        ------
        StopIteration
            If no frame is left.
        """
        ...

    def reset(self) -> None:
        """Rewind iteration to `start_frame`."""
        ...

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
        """
        ...

    def read_frame_seconds(self) -> NDArray[np.float64] | None:
        """
        Return when each frame is shown, without decoding the video.

        `VideoMetadata.fps` is an average, so only these times tell which frame is shown at
        a given time where the frame rate varies. The file is scanned on the first call.

        Returns
        -------
        NDArray[np.float64] | None
            Seconds from the first frame, by frame index and strictly ascending, or None
            when the file does not tell them. Where the frame rate is constant, they can
            run past the last frame.
        """
        ...

    def release(self) -> None:
        """Release every resource the reader holds; reading afterwards raises `RuntimeError`."""
        ...

    def __enter__(self) -> Self:
        """
        Enter a context that releases the reader on exit.

        Returns
        -------
        Self
            This reader.
        """
        ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the reader."""
        ...
