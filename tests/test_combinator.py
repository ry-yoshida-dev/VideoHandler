from pathlib import Path

import numpy as np
import pytest
from torch_modules import Device

from video_handler import (
    OpenCVVideoReader,
    OpenCVVideoWriter,
    StopCriteria,
    TorchCodecWriteOptions,
    VideoBackend,
    VideoCombinator,
    VideoCombinatorParameters,
    VideoReadParameters,
    VideoWriteParameters,
    VideoWriterFactory,
)
from video_handler.combinator.letterbox import LetterboxResizer

from .conftest import INTENSITY_PER_FRAME, SAMPLE_FRAME_COUNT, build_factory, output_path_in


class TestVideoCombinator:
    def test_grid_size_and_shortest_stop(
        self, tmp_path: Path, sample_video_path: str, backend: VideoBackend
    ) -> None:
        output_path = output_path_in(tmp_path, "grid.mp4")
        combinator = VideoCombinator(
            video_paths=[sample_video_path] * 3,
            output_path=output_path,
            parameters=VideoCombinatorParameters(rows=2, cell_height=48, cell_width=64),
            reader_factory=build_factory(backend),
        )
        assert combinator.combine() == SAMPLE_FRAME_COUNT
        with OpenCVVideoReader(output_path) as reader:
            assert (reader.metadata.height, reader.metadata.width) == (96, 128)

    def test_longest_stop_and_output_limit(self, tmp_path: Path, sample_video_path: str) -> None:
        longest = VideoCombinator(
            video_paths=[sample_video_path, sample_video_path],
            output_path=output_path_in(tmp_path, "longest.mp4"),
            parameters=VideoCombinatorParameters(
                rows=1,
                cell_height=24,
                cell_width=32,
                stop_criteria=StopCriteria.LONGEST_VIDEO_END,
            ),
            read_parameters=VideoReadParameters(start_frame=10),
        )
        assert longest.combine() == SAMPLE_FRAME_COUNT - 10
        limited = VideoCombinator(
            video_paths=[sample_video_path],
            output_path=output_path_in(tmp_path, "limited.mp4"),
            parameters=VideoCombinatorParameters(
                rows=1, cell_height=24, cell_width=32, max_output_frames=5
            ),
        )
        assert limited.combine() == 5

    def test_writes_with_the_chosen_backend(self, tmp_path: Path, sample_video_path: str) -> None:
        output_path = output_path_in(tmp_path, "torchcodec.mp4")
        combinator = VideoCombinator(
            video_paths=[sample_video_path] * 2,
            output_path=output_path,
            parameters=VideoCombinatorParameters(rows=1, cell_height=48, cell_width=64),
            writer_factory=VideoWriterFactory(
                VideoBackend.TORCHCODEC,
                torchcodec_options=TorchCodecWriteOptions(device=Device.CPU, crf=10.0),
            ),
        )
        assert combinator.combine() == SAMPLE_FRAME_COUNT
        with OpenCVVideoReader(output_path) as reader:
            assert (reader.metadata.height, reader.metadata.width) == (48, 128)

    @pytest.mark.parametrize(
        ("stop_criteria", "expected_count"),
        [(StopCriteria.SHORTEST_VIDEO_END, 6), (StopCriteria.LONGEST_VIDEO_END, 30)],
    )
    def test_inputs_of_different_lengths(
        self,
        tmp_path: Path,
        sample_video_path: str,
        stop_criteria: StopCriteria,
        expected_count: int,
    ) -> None:
        short_path = output_path_in(tmp_path, "short.mp4")
        with OpenCVVideoWriter(short_path) as writer:
            for _ in range(6):
                writer.write(np.full((48, 64, 3), 250, dtype=np.uint8))
        output_path = output_path_in(tmp_path, "grid.mp4")
        combinator = VideoCombinator(
            video_paths=[short_path, sample_video_path],
            output_path=output_path,
            parameters=VideoCombinatorParameters(
                rows=1,
                cell_height=48,
                cell_width=64,
                stop_criteria=stop_criteria,
                padding_color=(0, 0, 0),
            ),
            write_parameters=VideoWriteParameters(fps=12.0),
        )
        assert combinator.combine() == expected_count
        with OpenCVVideoReader(output_path) as reader:
            assert reader.metadata.fps == pytest.approx(12.0)
            assert reader.metadata.frame_count == expected_count
            last_frame = reader.read_frame_at(expected_count - 1)
        is_short_input_shown = float(last_frame[:, :60].mean()) > 200
        assert is_short_input_shown == (stop_criteria is StopCriteria.SHORTEST_VIDEO_END)
        # Encoding twice shifts the colors, but hardly the green channel.
        green_level = float(last_frame[:, 68:, 1].mean())
        assert round(green_level / INTENSITY_PER_FRAME) == expected_count - 1

    def test_requires_an_input(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            VideoCombinator([], output_path_in(tmp_path, "grid.mp4"))

    def test_refuses_to_overwrite_an_input(self, sample_video_path: str) -> None:
        with pytest.raises(ValueError):
            VideoCombinator([sample_video_path], sample_video_path)


class TestLetterboxResizer:
    @pytest.mark.parametrize("scale", [3, 7, 11, 13])
    def test_matching_aspect_ratio_leaves_no_padding(self, scale: int) -> None:
        resizer = LetterboxResizer(height=49, width=147, padding_color=(0, 0, 0))
        frame = np.full((49 * scale, 147 * scale, 3), 255, dtype=np.uint8)
        assert resizer.resize(frame).min() == 255
