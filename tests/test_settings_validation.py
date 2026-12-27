from collections.abc import Callable

import pytest

from video_handler import (
    OpenCVReadOptions,
    OpenCVWriteOptions,
    TorchCodecReadOptions,
    TorchCodecWriteOptions,
    VideoCombinatorParameters,
    VideoReaderFactory,
    VideoReadParameters,
    VideoWriteParameters,
    VideoWriterFactory,
)


@pytest.mark.parametrize(
    ("settings", "name", "value"),
    [
        (OpenCVReadOptions, "seek_mode", "exact"),
        (OpenCVReadOptions, "is_prefetch_enabled", 1),
        (TorchCodecReadOptions, "device", "cuda:0"),
        (TorchCodecReadOptions, "decode_run_length", 2.0),
        (OpenCVWriteOptions, "codec", "mp4v"),
        (TorchCodecWriteOptions, "preset", 3),
        (TorchCodecWriteOptions, "crf", "20"),
        (VideoReadParameters, "frame_step", 1.5),
        (VideoWriteParameters, "fps", True),
        (VideoCombinatorParameters, "stop_criteria", "shortest_video_end"),
        (VideoReaderFactory, "backend", "opencv"),
        (VideoWriterFactory, "backend", "opencv"),
    ],
)
def test_rejects_wrong_types(settings: Callable[..., object], name: str, value: object) -> None:
    with pytest.raises(TypeError):
        settings(**{name: value})


@pytest.mark.parametrize(
    ("settings", "name", "value"),
    [
        (OpenCVReadOptions, "seek_threshold", -1),
        (OpenCVReadOptions, "prefetch_queue_size", 0),
        (TorchCodecReadOptions, "decode_run_length", 0),
        (TorchCodecReadOptions, "ffmpeg_thread_count", -1),
        (TorchCodecWriteOptions, "batch_size", 0),
        (TorchCodecWriteOptions, "crf", float("nan")),
        (VideoWriteParameters, "fps", 0.0),
        (VideoWriteParameters, "fps", float("nan")),
        (VideoWriteParameters, "fps", float("inf")),
        (VideoCombinatorParameters, "rows", 0),
        (VideoCombinatorParameters, "padding_color", (0, 0, 256)),
    ],
)
def test_rejects_values_out_of_range(
    settings: Callable[..., object], name: str, value: object
) -> None:
    with pytest.raises(ValueError):
        settings(**{name: value})
