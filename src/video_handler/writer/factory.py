from dataclasses import dataclass, field

from parameter_validator import ParameterValidator

from ..backend import VideoBackend
from ..types import VideoFrame
from .backends import (
    OpenCVVideoWriter,
    OpenCVWriteOptions,
    TorchCodecVideoWriter,
    TorchCodecWriteOptions,
)
from .parameters import VideoWriteParameters
from .protocol import VideoFrameWriter


@dataclass(frozen=True)
class VideoWriterFactory:
    """
    Build writers for a backend chosen at runtime.

    Attributes
    ----------
    backend : VideoBackend
        Backend every built writer encodes with.
    opencv_options : OpenCVWriteOptions
        Options applied when `backend` is ``VideoBackend.OPENCV``.
    torchcodec_options : TorchCodecWriteOptions
        Options applied when `backend` is ``VideoBackend.TORCHCODEC``.
    """

    backend: VideoBackend = VideoBackend.OPENCV
    opencv_options: OpenCVWriteOptions = field(default_factory=OpenCVWriteOptions)
    torchcodec_options: TorchCodecWriteOptions = field(default_factory=TorchCodecWriteOptions)

    def __post_init__(self) -> None:
        """
        Validate the settings.

        Raises
        ------
        TypeError
            If the backend or the options have the wrong type.
        """
        ParameterValidator.require_instances(VideoBackend, backend=self.backend)
        ParameterValidator.require_instances(OpenCVWriteOptions, opencv_options=self.opencv_options)
        ParameterValidator.require_instances(
            TorchCodecWriteOptions, torchcodec_options=self.torchcodec_options
        )

    def build(
        self,
        output_path: str,
        parameters: VideoWriteParameters = VideoWriteParameters(),
    ) -> VideoFrameWriter[VideoFrame]:
        """
        Build a writer for one video file.

        Parameters
        ----------
        output_path : str
            Destination path; missing parent directories are created.
        parameters : VideoWriteParameters, optional
            Output frame rate.

        Returns
        -------
        VideoFrameWriter[VideoFrame]
            A writer taking frames of either layout.
        """
        match self.backend:
            case VideoBackend.OPENCV:
                return OpenCVVideoWriter(output_path, parameters, self.opencv_options)
            case VideoBackend.TORCHCODEC:
                return TorchCodecVideoWriter(output_path, parameters, self.torchcodec_options)
