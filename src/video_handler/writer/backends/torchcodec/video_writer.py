from __future__ import annotations

from typing import override

import torch
from torch_modules import Device
from torchcodec.encoders import Encoder, VideoStream

from ....device_resolver import TorchCodecDeviceResolver
from ....frame import FrameConverter
from ....types import RGBTensorFrame, VideoFrame
from ...parameters import VideoWriteParameters
from ...video_writer import BaseVideoWriter
from .options import TorchCodecWriteOptions


class TorchCodecVideoWriter(BaseVideoWriter[RGBTensorFrame]):
    """
    Encode frames into a video file with `torchcodec`.

    Frames are copied to the encode device and handed to `torchcodec`'s
    streaming encoder in batches, so memory stays bounded by `batch_size`
    regardless of the video length.

    Attributes
    ----------
    options : TorchCodecWriteOptions
        Device, codec and batching settings.
    device : Device
        Device encoding actually runs on, after resolving `options.device`.
    """

    def __init__(
        self,
        output_path: str,
        parameters: VideoWriteParameters = VideoWriteParameters(),
        options: TorchCodecWriteOptions = TorchCodecWriteOptions(),
    ) -> None:
        """
        Prepare the writer; the file is created on the first `write`.

        Parameters
        ----------
        output_path : str
            Destination path; its extension selects the container and missing
            parent directories are created.
        parameters : VideoWriteParameters, optional
            Output frame rate.
        options : TorchCodecWriteOptions, optional
            Device, codec and batching settings.
        """
        super().__init__(output_path, parameters)
        self.options: TorchCodecWriteOptions = options
        self.device: Device = TorchCodecDeviceResolver.resolve(options.device)
        self._encoder: Encoder | None = None
        self._stream: VideoStream | None = None
        self._pending_frames: list[RGBTensorFrame] = []

    @override
    def _convert(self, frame: VideoFrame) -> RGBTensorFrame:
        if isinstance(frame, torch.Tensor):
            return FrameConverter.as_rgb_tensor_frame(frame)
        return FrameConverter.bgr_to_rgb_tensor(frame)

    @override
    def _shape_of(self, frame: RGBTensorFrame) -> tuple[int, ...]:
        return tuple(frame.shape)

    @override
    def _open(self, frame: RGBTensorFrame) -> None:
        encoder = Encoder()
        stream = encoder.add_video(
            height=int(frame.shape[1]),
            width=int(frame.shape[2]),
            frame_rate=self.parameters.fps,
            device=self.device.torch_device,
            codec=self.options.codec,
            pixel_format=self.options.pixel_format,
            crf=self.options.crf,
            preset=self.options.preset,
        )
        encoder.open_file(self.output_path)
        self._encoder = encoder
        self._stream = stream

    @override
    def _encode(self, frame: RGBTensorFrame) -> None:
        # Copied, since the caller may reuse the frame's memory before the batch is encoded.
        self._pending_frames.append(frame.to(self.device.torch_device, copy=True))
        if len(self._pending_frames) >= self.options.batch_size:
            self._flush()

    def _flush(self) -> None:
        """Hand every buffered frame to the encoder."""
        if self._stream is None or not self._pending_frames:
            return
        batch = torch.stack(self._pending_frames)
        self._pending_frames = []
        self._stream.add_frames(batch)

    @override
    def _close(self) -> None:
        try:
            self._flush()
        finally:
            self._stream = None
            if self._encoder is not None:
                self._encoder.close()
                self._encoder = None
