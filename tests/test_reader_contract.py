from pathlib import Path

import pytest

from video_handler import VideoBackend, VideoFrameReader, VideoReadParameters
from video_handler.reader.frame_timeline_scanner import FrameTimelineScanner

from .conftest import (
    SAMPLE_FPS,
    SAMPLE_FRAME_COUNT,
    SAMPLE_HEIGHT,
    SAMPLE_WIDTH,
    build_factory,
    decode_frame_index,
)


class TestReaderContract:
    def test_metadata(self, sample_video_path: str, backend: VideoBackend) -> None:
        with build_factory(backend).build(sample_video_path) as reader:
            assert reader.metadata.frame_count == SAMPLE_FRAME_COUNT
            assert reader.metadata.width == SAMPLE_WIDTH
            assert reader.metadata.height == SAMPLE_HEIGHT
            assert reader.metadata.fps == pytest.approx(SAMPLE_FPS)
            assert len(reader) == SAMPLE_FRAME_COUNT

    @pytest.mark.parametrize("is_prefetch_enabled", [False, True], ids=["direct", "prefetch"])
    @pytest.mark.parametrize(
        "parameters",
        [
            VideoReadParameters(),
            VideoReadParameters(frame_step=3),
            VideoReadParameters(start_frame=5, frame_step=2, stop_frame=20),
            VideoReadParameters(frame_step=25),
        ],
        ids=["all", "step", "range", "seek"],
    )
    def test_iteration_yields_selected_frames(
        self,
        sample_video_path: str,
        backend: VideoBackend,
        parameters: VideoReadParameters,
        is_prefetch_enabled: bool,
    ) -> None:
        factory = build_factory(backend, is_prefetch_enabled)
        with factory.build(sample_video_path, parameters) as reader:
            indices = [decode_frame_index(frame) for frame in reader]
            assert reader.is_exhausted
        stop_frame = SAMPLE_FRAME_COUNT if parameters.stop_frame is None else parameters.stop_frame
        assert indices == list(range(parameters.start_frame, stop_frame, parameters.frame_step))

    def test_skip_and_last_frame_index(self, sample_video_path: str, backend: VideoBackend) -> None:
        parameters = VideoReadParameters(frame_step=2)
        with build_factory(backend).build(sample_video_path, parameters) as reader:
            assert reader.last_frame_index is None
            reader.skip()
            assert reader.last_frame_index == 0
            assert decode_frame_index(next(reader)) == 2
            assert reader.last_frame_index == 2

    def test_skip_raises_at_end(self, sample_video_path: str, backend: VideoBackend) -> None:
        parameters = VideoReadParameters(start_frame=28)
        with build_factory(backend).build(sample_video_path, parameters) as reader:
            reader.skip()
            reader.skip()
            with pytest.raises(StopIteration):
                reader.skip()

    def test_reset_restarts_iteration(self, sample_video_path: str, backend: VideoBackend) -> None:
        with build_factory(backend).build(sample_video_path) as reader:
            first_pass = [decode_frame_index(frame) for frame in reader]
            assert list(reader) == []
            reader.reset()
            assert reader.last_frame_index is None
            assert [decode_frame_index(frame) for frame in reader] == first_pass

    def test_random_access_keeps_iteration_position(
        self, sample_video_path: str, backend: VideoBackend
    ) -> None:
        with build_factory(backend).build(sample_video_path) as reader:
            assert decode_frame_index(next(reader)) == 0
            assert decode_frame_index(reader.read_frame_at(20)) == 20
            assert decode_frame_index(reader.read_frame_at(3)) == 3
            assert decode_frame_index(next(reader)) == 1

    def test_random_access_out_of_range(
        self, sample_video_path: str, backend: VideoBackend
    ) -> None:
        with build_factory(backend).build(sample_video_path) as reader, pytest.raises(IndexError):
            reader.read_frame_at(SAMPLE_FRAME_COUNT + 10)

    def test_frame_seconds(self, sample_video_path: str, backend: VideoBackend) -> None:
        with build_factory(backend).build(sample_video_path) as reader:
            seconds = reader.read_frame_seconds()
        assert seconds is not None
        expected = [index / SAMPLE_FPS for index in range(SAMPLE_FRAME_COUNT)]
        assert seconds.tolist() == pytest.approx(expected)

    def test_frame_seconds_are_none_where_the_file_has_no_times(
        self, sample_video_path: str, backend: VideoBackend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(FrameTimelineScanner, "timeline", None)
        with build_factory(backend).build(sample_video_path) as reader:
            assert reader.read_frame_seconds() is None

    def test_missing_file(self, backend: VideoBackend) -> None:
        with pytest.raises(FileNotFoundError):
            build_factory(backend).build("missing.mp4")

    @pytest.mark.parametrize("is_prefetch_enabled", [False, True], ids=["direct", "prefetch"])
    def test_a_released_reader_refuses_to_read(
        self, sample_video_path: str, backend: VideoBackend, is_prefetch_enabled: bool
    ) -> None:
        reader = build_factory(backend, is_prefetch_enabled).build(sample_video_path)
        next(reader)
        reader.release()
        reader.release()
        with pytest.raises(RuntimeError):
            next(reader)
        with pytest.raises(RuntimeError):
            reader.skip()
        with pytest.raises(RuntimeError):
            reader.read_frame_at(0)
        with pytest.raises(RuntimeError):
            reader.read_frame_seconds()

    def test_random_access_rejects_a_negative_index(
        self, sample_video_path: str, backend: VideoBackend
    ) -> None:
        with build_factory(backend).build(sample_video_path) as reader, pytest.raises(IndexError):
            reader.read_frame_at(-1)

    def test_implements_the_protocol(self, sample_video_path: str, backend: VideoBackend) -> None:
        with build_factory(backend).build(sample_video_path) as reader:
            assert isinstance(reader, VideoFrameReader)

    @pytest.mark.parametrize("is_prefetch_enabled", [False, True], ids=["direct", "prefetch"])
    def test_reading_and_skipping_mix(
        self, sample_video_path: str, backend: VideoBackend, is_prefetch_enabled: bool
    ) -> None:
        factory = build_factory(backend, is_prefetch_enabled)
        parameters = VideoReadParameters(start_frame=1, frame_step=2)
        with factory.build(sample_video_path, parameters) as reader:
            # Skips stay within a decode run of four frames, cross one, and leave one behind.
            for skip_count, expected in ((0, 1), (1, 5), (2, 11), (5, 23), (0, 25)):
                for _ in range(skip_count):
                    reader.skip()
                assert decode_frame_index(next(reader)) == expected
                assert reader.last_frame_index == expected

    @pytest.mark.parametrize(
        "parameters",
        [
            VideoReadParameters(start_frame=SAMPLE_FRAME_COUNT),
            VideoReadParameters(start_frame=5, stop_frame=5),
        ],
        ids=["past the end", "empty range"],
    )
    def test_an_empty_range_yields_nothing(
        self, sample_video_path: str, backend: VideoBackend, parameters: VideoReadParameters
    ) -> None:
        with build_factory(backend).build(sample_video_path, parameters) as reader:
            assert reader.is_exhausted
            assert list(reader) == []
            with pytest.raises(StopIteration):
                reader.skip()

    def test_the_last_frame_is_in_reach_and_the_next_is_not(
        self, sample_video_path: str, backend: VideoBackend
    ) -> None:
        with build_factory(backend).build(sample_video_path) as reader:
            last_frame = reader.read_frame_at(SAMPLE_FRAME_COUNT - 1)
            assert decode_frame_index(last_frame) == SAMPLE_FRAME_COUNT - 1
            with pytest.raises(IndexError):
                reader.read_frame_at(SAMPLE_FRAME_COUNT)

    def test_a_file_that_is_no_video_is_refused(
        self, tmp_path: Path, backend: VideoBackend
    ) -> None:
        path = tmp_path / "text.mp4"
        path.write_text("not a video")
        with pytest.raises((ValueError, RuntimeError)):
            build_factory(backend).build(str(path))

    def test_text_form_names_the_file(self, sample_video_path: str, backend: VideoBackend) -> None:
        with build_factory(backend).build(sample_video_path) as reader:
            assert sample_video_path in str(reader)
