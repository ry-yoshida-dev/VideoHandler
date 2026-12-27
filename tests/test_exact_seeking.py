import shutil
import subprocess
from pathlib import Path

import pytest

from video_handler import (
    OpenCVReadOptions,
    OpenCVVideoReader,
    SeekMode,
    VideoBackend,
    VideoReadParameters,
)
from video_handler.reader.frame_timeline_scanner import FrameTimelineScanner

from .conftest import (
    SAMPLE_FRAME_COUNT,
    SAMPLE_HEIGHT,
    SAMPLE_WIDTH,
    build_factory,
    decode_frame_index,
)

SEEKS_ALWAYS = OpenCVReadOptions(seek_threshold=0)
REQUESTED: tuple[int, ...] = (25, 3, 17, 29, 10, 16, 0, 28)
H264: tuple[str, ...] = ("-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "5", "-g", "6")
# Ten frames at 30 fps, then ten long gaps, then 60 fps.
VARIABLE_TIMES = "settb=1/600,setpts='if(lt(N,10),N*20,if(lt(N,20),200+(N-10)*300,3200+(N-20)*10))'"


@pytest.fixture(scope="module")
def ffmpeg(sample_video_path: str) -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        pytest.skip("needs the ffmpeg command")
    return path


def convert(ffmpeg: str, source: str, target: Path, *arguments: str) -> str:
    command = [ffmpeg, "-y", "-loglevel", "error", "-i", source, *arguments, str(target)]
    subprocess.run(command, check=True)
    return str(target)


@pytest.fixture(scope="module")
def variable_video_path(
    ffmpeg: str, sample_video_path: str, tmp_path_factory: pytest.TempPathFactory
) -> str:
    target = tmp_path_factory.mktemp("variable") / "variable.mp4"
    encoding = ("-fps_mode", "passthrough", "-enc_time_base", "1/600", *H264, "-bf", "2")
    return convert(ffmpeg, sample_video_path, target, "-vf", VARIABLE_TIMES, *encoding)


class TestExactSeeking:
    def test_random_access_with_variable_frame_rate(
        self, variable_video_path: str, backend: VideoBackend
    ) -> None:
        with build_factory(backend).build(variable_video_path) as reader:
            assert [decode_frame_index(reader.read_frame_at(i)) for i in REQUESTED] == list(
                REQUESTED
            )

    def test_every_seek_reaches_its_frame(self, variable_video_path: str) -> None:
        with OpenCVVideoReader(variable_video_path, options=SEEKS_ALWAYS) as reader:
            assert [decode_frame_index(reader.read_frame_at(i)) for i in REQUESTED] == list(
                REQUESTED
            )

    def test_variable_times_are_read_without_decoding(self, variable_video_path: str) -> None:
        timeline = FrameTimelineScanner(variable_video_path).timeline
        assert timeline is not None
        assert timeline.frame_count == SAMPLE_FRAME_COUNT
        assert not timeline.is_uniform
        assert timeline.milliseconds[11] == pytest.approx(500 / 0.6, abs=1)

    def test_frame_seconds_follow_a_variable_frame_rate(
        self, variable_video_path: str, backend: VideoBackend
    ) -> None:
        with build_factory(backend).build(variable_video_path) as reader:
            seconds = reader.read_frame_seconds()
        assert seconds is not None
        expected = [*(i / 30 for i in range(10)), *(1 / 3 + i / 2 for i in range(10))]
        expected += [16 / 3 + i / 60 for i in range(10)]
        assert seconds.tolist() == pytest.approx(expected, abs=2e-3)

    def test_steps_that_seek_with_variable_frame_rate(self, variable_video_path: str) -> None:
        parameters = VideoReadParameters(start_frame=4, frame_step=7)
        with OpenCVVideoReader(variable_video_path, parameters, SEEKS_ALWAYS) as reader:
            assert [decode_frame_index(frame) for frame in reader] == [4, 11, 18, 25]

    def test_approximate_mode_reads_constant_frame_rate(self, sample_video_path: str) -> None:
        options = OpenCVReadOptions(seek_threshold=0, seek_mode=SeekMode.APPROXIMATE)
        with OpenCVVideoReader(sample_video_path, options=options) as reader:
            assert [decode_frame_index(reader.read_frame_at(i)) for i in REQUESTED] == list(
                REQUESTED
            )

    @pytest.mark.parametrize("name", ["raw.h264", "stream.ts", "video.mkv", "video.avi"])
    def test_random_access_matches_iteration_in_other_containers(
        self, ffmpeg: str, sample_video_path: str, tmp_path: Path, name: str
    ) -> None:
        path = convert(ffmpeg, sample_video_path, tmp_path / name, *H264)
        with OpenCVVideoReader(path, options=SEEKS_ALWAYS) as reader:
            iterated = [decode_frame_index(frame) for frame in reader]
            assert len(iterated) >= 29
            accessed = [
                decode_frame_index(reader.read_frame_at(index))
                for index in reversed(range(len(iterated)))
            ]
        assert accessed[::-1] == iterated

    def test_random_access_matches_iteration_in_a_trimmed_video(
        self, ffmpeg: str, variable_video_path: str, tmp_path: Path
    ) -> None:
        target = tmp_path / "trimmed.mp4"
        command = [ffmpeg, "-y", "-loglevel", "error", "-ss", "0.3", "-i", variable_video_path]
        subprocess.run([*command, "-c", "copy", str(target)], check=True)
        with OpenCVVideoReader(str(target), options=SEEKS_ALWAYS) as reader:
            iterated = [decode_frame_index(frame) for frame in reader]
            accessed = [
                decode_frame_index(reader.read_frame_at(index))
                for index in reversed(range(len(iterated)))
            ]
        assert accessed[::-1] == iterated

    def test_skipping_ends_where_the_frame_count_is_unknown(
        self, ffmpeg: str, sample_video_path: str, tmp_path: Path
    ) -> None:
        path = convert(ffmpeg, sample_video_path, tmp_path / "raw.h264", *H264)
        with OpenCVVideoReader(path) as reader:
            assert reader.metadata.frame_count == 0
            assert len(reader) == 0
            skipped = 0
            while skipped < 100:
                try:
                    reader.skip()
                except StopIteration:
                    break
                skipped += 1
        assert 29 <= skipped <= 30

    def test_rotation_metadata_is_applied(
        self, ffmpeg: str, sample_video_path: str, tmp_path: Path, backend: VideoBackend
    ) -> None:
        target = tmp_path / "rotated.mp4"
        command = [ffmpeg, "-y", "-loglevel", "error", "-display_rotation", "90"]
        subprocess.run([*command, "-i", sample_video_path, "-c", "copy", str(target)], check=True)
        with build_factory(backend).build(str(target)) as reader:
            assert (reader.metadata.height, reader.metadata.width) == (SAMPLE_WIDTH, SAMPLE_HEIGHT)
            shape = next(reader).shape
        assert sorted(shape) == sorted((3, SAMPLE_WIDTH, SAMPLE_HEIGHT))
        assert tuple(size for size in shape if size != 3) == (SAMPLE_WIDTH, SAMPLE_HEIGHT)
