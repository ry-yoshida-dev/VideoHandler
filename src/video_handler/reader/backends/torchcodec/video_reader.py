from __future__ import annotations

from typing import override

from torch_modules import Device

from ....device_resolver import TorchCodecDeviceResolver
from ....metadata import VideoMetadata
from ....types import RGBTensorFrame
from ...frame_source import FrameSource
from ...parameters import VideoReadParameters
from ...prefetch import PrefetchBuffer
from ...video_reader import BaseVideoReader
from .cursor import TorchCodecFrameCursor
from .decoder import TorchCodecDecoder
from .options import TorchCodecReadOptions


class TorchCodecVideoReader(BaseVideoReader[RGBTensorFrame]):
    """
    Read `RGBTensorFrame` frames from a video file with `torchcodec`.

    Frames are returned as decoded, shape ``(3, H, W)`` uint8 RGB on the decode
    device, with no channel flip, device transfer or NumPy conversion. Frames
    yielded during iteration are views into the current decoded run, so keeping
    one keeps the memory of its whole run.

    Attributes
    ----------
    options : TorchCodecReadOptions
        Device, run length, seek and prefetch settings.
    device : Device
        Device decoding actually runs on, after resolving `options.device`.
    """

    def __init__(
        self,
        video_path: str,
        parameters: VideoReadParameters = VideoReadParameters(),
        options: TorchCodecReadOptions = TorchCodecReadOptions(),
    ) -> None:
        """
        Open the video.

        Parameters
        ----------
        video_path : str
            Path to the video file.
        parameters : VideoReadParameters, optional
            Frames yielded by iteration, by default every frame.
        options : TorchCodecReadOptions, optional
            Device, run length, seek and prefetch settings.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        RuntimeError
            If `torchcodec` cannot determine the stream metadata.
        """
        super().__init__(video_path, parameters)
        self.options: TorchCodecReadOptions = options
        self.device: Device = TorchCodecDeviceResolver.resolve(options.device)
        self._random_access_decoder: TorchCodecDecoder | None = self._open_decoder()
        self._metadata: VideoMetadata = self._random_access_decoder.metadata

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

    def _open_decoder(self) -> TorchCodecDecoder:
        """
        Open a decoder of the video.

        Returns
        -------
        TorchCodecDecoder
            Decoder on `device`.
        """
        return TorchCodecDecoder(
            self.video_path,
            self.device,
            seek_mode=self.options.seek_mode,
            ffmpeg_thread_count=self.options.ffmpeg_thread_count,
        )

    @override
    def _open_source(self) -> FrameSource[RGBTensorFrame]:
        cursor = TorchCodecFrameCursor(
            decoder=self._open_decoder(),
            parameters=self.parameters,
            decode_run_length=self.options.decode_run_length,
        )
        if self.options.is_prefetch_enabled:
            return PrefetchBuffer(cursor, self.options.prefetch_queue_size)
        return cursor

    @override
    def _decode_frame_at(self, frame_index: int) -> RGBTensorFrame:
        if self._random_access_decoder is None:
            raise RuntimeError(f"The reader has already been released: {self.video_path}")
        return self._random_access_decoder.read_at(frame_index)

    @override
    def _release_random_access(self) -> None:
        # `torchcodec` has no explicit close; dropping the decoder frees it.
        self._random_access_decoder = None

    @override
    def __str__(self) -> str:
        """
        Describe the reader by its file, device and stream.

        Returns
        -------
        str
            Class name, path, device and metadata.
        """
        return (
            f"TorchCodecVideoReader(video_path={self.video_path}, device={self.device}, "
            + f"metadata={self._metadata})"
        )
