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
        (TorchCodecReadOptions, "prefetch_queue_size", 0),
        (OpenCVWriteOptions, "frame_label_start", -1),
        (OpenCVWriteOptions, "frame_label_step", 0),
        (TorchCodecWriteOptions, "batch_size", 0),
        (TorchCodecWriteOptions, "crf", float("nan")),
        (VideoWriteParameters, "fps", 0.0),
        (VideoWriteParameters, "fps", float("nan")),
        (VideoWriteParameters, "fps", float("inf")),
        (VideoCombinatorParameters, "rows", 0),
        (VideoCombinatorParameters, "cell_height", 0),
        (VideoCombinatorParameters, "cell_width", 0),
        (VideoCombinatorParameters, "max_output_frames", 0),
        (VideoCombinatorParameters, "padding_color", (-1, 0, 0)),
        (VideoCombinatorParameters, "padding_color", (0, 0, 256)),
    ],
)
def test_rejects_values_out_of_range(
    settings: Callable[..., object], name: str, value: object
) -> None:
    with pytest.raises(ValueError):
        settings(**{name: value})


def test_accepts_values_at_the_limits() -> None:
    OpenCVReadOptions(seek_threshold=0, prefetch_queue_size=1)
    TorchCodecReadOptions(decode_run_length=1, prefetch_queue_size=1, ffmpeg_thread_count=0)
    OpenCVWriteOptions(frame_label_start=0, frame_label_step=1)
    TorchCodecWriteOptions(batch_size=1, crf=0)
    VideoReadParameters(start_frame=5, stop_frame=5)
    VideoCombinatorParameters(
        rows=1, cell_height=1, cell_width=1, max_output_frames=1, padding_color=(0, 0, 255)
    )
