from dataclasses import dataclass

from parameter_validator import ParameterValidator
from torch_modules import Device

from ...seek_mode import SeekMode


@dataclass(frozen=True)
class TorchCodecReadOptions:
    """
    Settings specific to `TorchCodecVideoReader`.

    Attributes
    ----------
    device : Device | None
        Device to decode on; CUDA decodes on the GPU's NVDEC hardware. None takes
        CUDA where available, else the CPU. A device `torchcodec` cannot use here
        falls back to ``Device.CPU`` with a warning.
    decode_run_length : int
        Frames decoded per call while iterating. Larger runs amortize the
        per-call cost at the price of device memory.
    is_prefetch_enabled : bool
        Whether iteration decodes ahead in a background thread.
    prefetch_queue_size : int
        Maximum number of frames decoded ahead when prefetching.
    seek_mode : SeekMode
        Whether the file is scanned on opening for the position of every frame.
    ffmpeg_thread_count : int
        Threads decoding on the CPU; 0 lets FFmpeg choose. No effect on CUDA.
    """

    device: Device | None = None
    decode_run_length: int = 16
    is_prefetch_enabled: bool = False
    prefetch_queue_size: int = 2
    seek_mode: SeekMode = SeekMode.EXACT
    ffmpeg_thread_count: int = 1

    def __post_init__(self) -> None:
        """
        Validate the options.

        Raises
        ------
        TypeError
            If any option has the wrong type.
        ValueError
            If any option is out of range.
        """
        if self.device is not None:
            ParameterValidator.require_instances(Device, device=self.device)
        ParameterValidator.require_integers(
            decode_run_length=self.decode_run_length,
            prefetch_queue_size=self.prefetch_queue_size,
            ffmpeg_thread_count=self.ffmpeg_thread_count,
        )
        ParameterValidator.require_booleans(is_prefetch_enabled=self.is_prefetch_enabled)
        ParameterValidator.require_instances(SeekMode, seek_mode=self.seek_mode)
        if self.ffmpeg_thread_count < 0:
            raise ValueError(
                f"ffmpeg_thread_count must be non-negative, got {self.ffmpeg_thread_count}"
            )
        if self.decode_run_length < 1:
            raise ValueError(f"decode_run_length must be at least 1, got {self.decode_run_length}")
        if self.prefetch_queue_size < 1:
            raise ValueError(
                f"prefetch_queue_size must be at least 1, got {self.prefetch_queue_size}"
            )
