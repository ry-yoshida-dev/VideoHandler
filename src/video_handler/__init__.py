"""Backend-agnostic video reading and writing over OpenCV and torchcodec."""

from .backend import VideoBackend
from .combinator import StopCriteria, VideoCombinator, VideoCombinatorParameters
from .frame import FrameConverter, IndexedFrame
from .location import Iso6709Parser, VideoLocation, VideoLocationReader
from .metadata import VideoMetadata
from .reader import (
    OpenCVReadOptions,
    OpenCVVideoReader,
    SeekMode,
    TorchCodecReadOptions,
    TorchCodecVideoReader,
    VideoFrameReader,
    VideoReaderFactory,
    VideoReadParameters,
)
from .types import BGRFrame, RGBTensorFrame, VideoFrame
from .writer import (
    OpenCVVideoWriter,
    OpenCVWriteOptions,
    TorchCodecVideoWriter,
    TorchCodecWriteOptions,
    VideoCodec,
    VideoFrameWriter,
    VideoWriteParameters,
    VideoWriterFactory,
)

__all__ = [
    "BGRFrame",
    "FrameConverter",
    "IndexedFrame",
    "Iso6709Parser",
    "OpenCVReadOptions",
    "OpenCVVideoReader",
    "OpenCVVideoWriter",
    "OpenCVWriteOptions",
    "RGBTensorFrame",
    "SeekMode",
    "StopCriteria",
    "TorchCodecReadOptions",
    "TorchCodecVideoReader",
    "TorchCodecVideoWriter",
    "TorchCodecWriteOptions",
    "VideoBackend",
    "VideoCodec",
    "VideoCombinator",
    "VideoCombinatorParameters",
    "VideoFrame",
    "VideoFrameReader",
    "VideoFrameWriter",
    "VideoLocation",
    "VideoLocationReader",
    "VideoMetadata",
    "VideoReadParameters",
    "VideoReaderFactory",
    "VideoWriteParameters",
    "VideoWriterFactory",
]
