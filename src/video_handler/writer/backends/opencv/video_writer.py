from __future__ import annotations

from typing import override

import cv2

from ....frame import FrameConverter
from ....types import BGRFrame, VideoFrame
from ...parameters import VideoWriteParameters
from ...video_writer import BaseVideoWriter
from .frame_label_drawer import FrameLabelDrawer
from .options import OpenCVWriteOptions


class OpenCVVideoWriter(BaseVideoWriter[BGRFrame]):
    """
    Encode frames into a video file with `cv2.VideoWriter`.

    OpenCV does not report a frame it failed to write, such as on a full disk.

    Attributes
    ----------
    options : OpenCVWriteOptions
        Codec and frame-label settings.
    """

    def __init__(
        self,
        output_path: str,
        parameters: VideoWriteParameters = VideoWriteParameters(),
        options: OpenCVWriteOptions = OpenCVWriteOptions(),
    ) -> None:
        """
        Prepare the writer; the file is created on the first `write`.

        Parameters
        ----------
        output_path : str
            Destination path; missing parent directories are created.
        parameters : VideoWriteParameters, optional
            Output frame rate.
        options : OpenCVWriteOptions, optional
            Codec and frame-label settings.
        """
        super().__init__(output_path, parameters)
        self.options: OpenCVWriteOptions = options
        self._writer: cv2.VideoWriter | None = None
        self._frame_label_drawer: FrameLabelDrawer | None = (
            FrameLabelDrawer(options.frame_label_start, options.frame_label_step)
            if options.is_frame_label_enabled
            else None
        )

    @override
    def _convert(self, frame: VideoFrame) -> BGRFrame:
        return FrameConverter.to_bgr(frame)

    @override
    def _shape_of(self, frame: BGRFrame) -> tuple[int, ...]:
        return frame.shape

    @override
    def _open(self, frame: BGRFrame) -> None:
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(
            self.output_path, self.options.codec.fourcc, self.parameters.fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(
                f"OpenCV could not open a writer for {self.output_path} "
                + f"with codec {self.options.codec.value}"
            )
        self._writer = writer

    @override
    def _encode(self, frame: BGRFrame) -> None:
        if self._writer is not None:
            self._writer.write(
                frame if self._frame_label_drawer is None else self._frame_label_drawer.draw(frame)
            )

    @override
    def _close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
