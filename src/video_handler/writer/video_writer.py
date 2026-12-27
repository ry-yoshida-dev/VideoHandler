from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from types import TracebackType
from typing import Self

from ..types import VideoFrame
from .parameters import VideoWriteParameters

logger: logging.Logger = logging.getLogger(__name__)


class BaseVideoWriter[FrameT](ABC):
    """
    Frame checks and lifetime shared by the writers of every backend.

    Implements `VideoFrameWriter[VideoFrame]`: a writer takes frames of either
    layout and converts them to `FrameT`, the layout its backend encodes.

    Attributes
    ----------
    parameters : VideoWriteParameters
        Output frame rate.
    """

    def __init__(self, output_path: str, parameters: VideoWriteParameters) -> None:
        """
        Prepare the output directory; the file is created on the first `write`.

        Parameters
        ----------
        output_path : str
            Destination path; missing parent directories are created.
        parameters : VideoWriteParameters
            Output frame rate.
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        self._output_path: str = output_path
        self.parameters: VideoWriteParameters = parameters
        self._frame_shape: tuple[int, ...] | None = None
        self._written_frame_count: int = 0
        self._is_released: bool = False

    @abstractmethod
    def _convert(self, frame: VideoFrame) -> FrameT:
        """
        Convert a frame to the layout the backend encodes.

        Parameters
        ----------
        frame : VideoFrame
            Frame of either layout.

        Returns
        -------
        FrameT
            The validated frame.
        """

    @abstractmethod
    def _shape_of(self, frame: FrameT) -> tuple[int, ...]:
        """
        Return the shape every frame must share.

        Parameters
        ----------
        frame : FrameT
            Converted frame.

        Returns
        -------
        tuple[int, ...]
            Shape in the layout of the backend.
        """

    @abstractmethod
    def _open(self, frame: FrameT) -> None:
        """
        Create the encoder and the output file.

        Parameters
        ----------
        frame : FrameT
            First frame, giving the frame size.
        """

    @abstractmethod
    def _encode(self, frame: FrameT) -> None:
        """
        Hand one frame to the open encoder.

        Parameters
        ----------
        frame : FrameT
            Frame of the size the encoder was opened with.
        """

    @abstractmethod
    def _close(self) -> None:
        """Flush the open encoder and finalize the file."""

    @property
    def output_path(self) -> str:
        """
        Return the destination path.

        Returns
        -------
        str
            Path the video is written to.
        """
        return self._output_path

    @property
    def written_frame_count(self) -> int:
        """
        Return how many frames have been written.

        Returns
        -------
        int
            Number of frames accepted by `write`, including any still buffered.
        """
        return self._written_frame_count

    def write(self, frame: VideoFrame) -> None:
        """
        Append one frame to the video.

        Parameters
        ----------
        frame : VideoFrame
            BGR array of shape ``(H, W, 3)`` or RGB tensor of shape ``(3, H, W)``.
            It may be modified once this returns.

        Raises
        ------
        TypeError
            If the frame is not uint8.
        ValueError
            If the frame has another layout, or another size than the first one.
        RuntimeError
            If the writer has been released or the file cannot be created.
        """
        if self._is_released:
            raise RuntimeError(f"The writer has already been released: {self._output_path}")
        converted_frame = self._convert(frame)
        frame_shape = self._shape_of(converted_frame)
        if self._frame_shape is None:
            self._open(converted_frame)
            self._frame_shape = frame_shape
        elif frame_shape != self._frame_shape:
            raise ValueError(f"Frame shape must stay {self._frame_shape}, got {frame_shape}")
        self._encode(converted_frame)
        self._written_frame_count += 1

    def release(self) -> None:
        """
        Finalize the file. Calling it again has no effect.

        No file is created when no frame has been written.
        """
        if self._is_released:
            return
        self._is_released = True
        if self._frame_shape is None:
            return
        self._close()
        logger.info("Video written: %s (%d frames)", self._output_path, self._written_frame_count)

    def __enter__(self) -> Self:
        """
        Enter a context that releases the writer on exit.

        Returns
        -------
        Self
            This writer.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the writer."""
        self.release()
